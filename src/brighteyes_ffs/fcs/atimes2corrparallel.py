import re
from .fcs2corr import Correlations, Correlations_chunks
from .atimes_data import atimes_data_2_duration, load_atimes_data, atimes_data_2_channels
import numpy as np
from .extract_spad_photon_streams import extract_spad_photon_streams


def atimes_file_2_corr(fname,
                       list_of_g=['central', 'sum3', 'sum5'],
                       accuracy=16,
                       split=10,
                       time_trace=False,
                       root=0,
                       list_of_g_out=None,
                       averaging=None,
                       parallel_prefer=None,
                       use_cython = True,
                       min_step=0,
                       perform_coarsening=True,
                       print_info=True):
    """
    Calculate correlations between several photon streams with arrival times
    stored in an h5 or ptu TCSPC file

    Parameters
    ----------
    fname : str
        Path to the file
    list_of_g : list
        List of correlations to calculate
        e.g. [4, 12, 'sum3', 'sum5', 'x1011'] or ['crossAll']
    accuracy : float, optional
        Accuracy with which to calculate G. The default is 50.
    root : int, optional
        used for GUI only to pass progress. The default is 0.
    averaging : list of strings
        used to average cross correlations, e.g.
        averaging = ['14x12+15x3', '10x12+9x3', '12x14+3x15']
        averages the xcorr between ch14x12 and ch15x13 and saves them
        in a field with name from "list_of_g_out". THe length of averaging list
        and list_of_g_out must be the same
    split : float, optional
        Chunks size (s) with which to split the data. The default is 10.
    time_trace : boolean
        If true, return also the time trace
    list_of_g_out : list of strings, optional
        Names of the correlation curves. The default is None.
    min_step : int, optional
        Minimum correlation lag time calculated as a power of 2
        E.g. if arrival times are in ps, then min_step = 10 means
        min lag time = 2**10 ps = 1024 ps
        Used to speed up calculation
    perform_coarsening : bool, optional
        Apply time coarsening every xx tau calculations to speed up the calculation by binning the data
        xx = accuracy

    Returns
    -------
    G : object
        object with [N x 2] matrices with tau and G values
    data : np.array(1000 x Nc)
        2D array with the photon time traces for each channel
        The full time trace is compressed into 1000 points per channel

    """
    if list_of_g_out is None and 'crossAll' not in list_of_g:
        list_of_g_out = list_of_g
    
    raw_data = load_atimes_data(fname, channels='auto', perform_calib=False)

    maxseg = 1000
    
    all_ch = atimes_data_2_channels(raw_data) # list of all channels, sorted
    data = np.zeros((maxseg, len(all_ch)))
    duration = atimes_data_2_duration(raw_data, macrotime=raw_data.macrotime, subtract_start_time=False) # s
    time_bins = np.linspace(0, duration, maxseg + 1)
    
    for idet, det in enumerate(all_ch):
        time = getattr(raw_data, det)[:,0]
        timeAbs = time * raw_data.macrotime
        [Itrace, timeBins] = np.histogram(timeAbs, time_bins)
        data[:, idet] = Itrace[0:] #/ (timeBins[2] - timeBins[1]) / 1e3

    if raw_data.tcspc:
        filters = 'all'
    else:
        filters = [1]

    G = atimes_2_corrs_parallel(raw_data,
                                list_of_g,
                                accuracy=accuracy,
                                taumax="auto",
                                perform_coarsening=perform_coarsening,
                                logtau=True,
                                root=root,
                                split=split,
                                averaging=averaging,
                                list_of_g_out=list_of_g_out,
                                parallel_prefer=parallel_prefer,
                                use_cython=use_cython,
                                min_step=min_step,
                                print_info=print_info,
                                filters=filters)
    G.dwell_time = 1e-12 # timeBins[2] - timeBins[1]
    
    if time_trace:
        return G, data
    
    return G
    


def atimes_2_corrs_parallel(data,
                            list_of_g,
                            accuracy=50,
                            taumax="auto",
                            root=0,
                            averaging=None,
                            perform_coarsening=True,
                            logtau=True,
                            split=10,
                            list_of_g_out=None,
                            parallel_prefer=None,
                            use_cython=True,
                            min_step=0,
                            filters='all',
                            print_info=True):
    """
    Calculate correlations between several photon streams with arrival times
    stored in macrotimes, using parallel computing to speed up the process

    Parameters
    ----------
    data : arrival times object
        Object having fields det0, det1, ..., det24 which contain
        the macrotimes of the photon arrivals [in a.u.].
        In addition, the object must have a field "data.macrotime" containing
        the macrotime unit in s (e.g. 1e-12 for ps)
    list_of_g : list
        List of correlations to calculate
        e.g. [4, 12, 'sum3', 'sum5', 'x1011'] or ['crossAll']
    accuracy : float, optional
        Accuracy with which to calculate G. The default is 50.
    taumax : float or string, optional
        Maximum tau value for which to calculate G. The default is "auto".
    root : int, optional
        used for GUI only to pass progress. The default is 0.
    averaging : list of strings
        used to average cross correlations, e.g.
        averaging = ['14x12+15x3', '10x12+9x3', '12x14+3x15']
        averages the xcorr between ch14x12 and ch15x13 and saves them
        in a field with name from "list_of_g_out". THe length of averaging list
        and list_of_g_out must be the same
    perform_coarsening : Boolean, optional
        Perform coarsening. The default is True.
    logtau : Boolean, optional
        Use log spaced tau values. The default is True.
    split : float, optional
        Chunks size (s) with which to split the data. The default is 10.
    list_of_g_out : list of strings, optional
        used for GUI only. The default is None.
    filters : list
        List of numbers with filtered correlations to calculate
        E.g. [0, 2] means calculate the unfiltered correlations,
        and the filtered ones using the second filter

    Returns
    -------
    G : object
        object with [N x 2] matrices with tau and G values

    """

    all_ch = atimes_data_2_channels(data) # number of ch

    n_ch = len(all_ch)
    if n_ch < 1:
        return None
    
    calc_all_xcorr = False

    if "crossAll" in list_of_g or "cross_all" in list_of_g or "crossall" in list_of_g:

        if use_cython:
            try:
                from correlation_kernels import atimes_2_all_crosscorr as atimes_2_all_crosscorr
                if print_info:
                    print('using cython')
            except:
                from .atimes2corr import atimes_2_all_crosscorr
        else:
            from .atimes2corr import atimes_2_all_crosscorr

        progress = 0
        n_filter = data.num_filters + 1 # include unfiltered
        if not data.tcspc:
            n_filter = 1

        for filt in range(n_filter):
            if print_info:
                print("Filter " + str(filt))
            if len(list_of_g) > 1:
                select_channels_list = list_of_g[1]
                channel_offset = None
            else:
                select_channels_list = 'all'
                list_all_channels = data.all_channels
                list_all_channels = np.asarray([int(k[3:]) for k in list_all_channels])
                channel_offset = np.min(list_all_channels)

            data_xcorr = data.to_time_channel_array(filt, select_channels=select_channels_list)
            data_xcorr[:, 0] = data_xcorr[:, 0] - data_xcorr[0, 0]
            duration = data_xcorr[-1, 0] * data.macrotime # s
            n_chunks = int(np.floor(duration / split))
            n_ch = np.shape(data_xcorr)[1] - 1

            for c in range(n_chunks):
                if root != 0:
                    root.progress = progress / n_chunks / n_filter
                if print_info:
                    print("     Calculating correlation chunk " + str(c) + " of " + str(n_chunks))
                progress += 1

                tstart = c * split / data.macrotime
                tstop = (c + 1) * split / data.macrotime
                start = np.searchsorted(data_xcorr[:,0], tstart, side="left")
                stop = np.searchsorted(data_xcorr[:,0], tstop, side="right")

                if taumax == 'auto':
                    taumax = duration / n_chunks / 10

                tau, g_all = atimes_2_all_crosscorr(data_xcorr[start:stop,:], data.macrotime, accuracy=accuracy, taumax=taumax, perform_coarsening=perform_coarsening, logtau=logtau, min_step=min_step)

                if progress == 1:
                    n_times = len(tau)
                    g_cross_all = np.zeros((1, n_chunks, np.shape(g_all)[1], np.shape(g_all)[1], n_times, n_filter))
                    corrs = Correlations_chunks(np.zeros((n_chunks, np.shape(g_all)[1], np.shape(g_all)[1], n_times, 1+n_filter)))

                g_cross_all[0, c, :, :, :, filt] = g_all

                corrs.chunks[c,:,:,:,filt+1] = g_all
                corrs.chunks[c,:,:,:,0] = tau

        if averaging is None:
            Gall_obj = Correlations()
            for i in range(np.shape(g_all)[1]):
                for j in range(np.shape(g_all)[1]):
                    name = data.all_channels[i] + 'x' + data.all_channels[j][3:]
                    Gall_obj.add_corr_chunks(name, corrs.chunks[:,i, j, :, :])
                    Gall_obj.list_of_g_out.append(name)

            return Gall_obj
        else:
            G = Correlations()
            g_cross_all = g_cross_all[0] # [chunk, channel, channel, tau, filter]
            g_cross_all = np.moveaxis(g_cross_all, -1, 0) # [filter, chunk, channel, channel, tau]
            g_cross_all = np.moveaxis(g_cross_all, -1, 2)  # [filter, chunk, tau, channel, channel]
            add_cross_all_to_G(G, g_cross_all, tau, averaging, list_of_g_out, channels_order=[i+channel_offset for i in range(data.num_channels)]) # [Nf, Nc, G, c0, c1]
            return G

    elif averaging is not None:
        n_ch = int(all_ch[-1][3:])
    
    G = Correlations()

    calcAv = False
    if 'av' in list_of_g:
        # calculate the correlations of all channels and calculate average
        list_of_g.remove('av')
        list_of_g += list(range(n_ch))
        calcAv = True
    
    # keep track of which xcorrs are calculated in case of crossAll
    c0_all = []
    c1_all = []
    
    corrs_chunks = []
    G.list_of_g_out = []

    for idx_corr, corr in enumerate(list_of_g):
        if root != 0:
            root.progress = idx_corr / len(list_of_g)
        if print_info:
            print("Calculating correlation " + str(corr))
        
        if list_of_g_out is not None and not calc_all_xcorr and averaging is None:
            attrname = list_of_g_out[idx_corr]
            #idx_corr += 1
        elif calc_all_xcorr or averaging is not None:
            attrname = None
        else:
            attrname = None

        if type(corr) is str and corr[0] == "A":
            list_of_corr = [int(ch_nr) for ch_nr in re.findall(r'\d+', corr[1:])]
        else:
            list_of_corr = [corr]

        for idx_corr_av, single_corr in enumerate(list_of_corr):
            # extract atimes t0, t1 and some other data
            t0, t1, corrname, crossCorr, dataExtr, dataExtr1, c0, c1, duration, n_chunks, data_macrotime = extract_atimes_for_corr(data, single_corr, split, print_info=print_info)

            if taumax == 'auto':
                taumax = duration / n_chunks / 10

            # CALCULATE CORRELATIONS
            # go over all filters
            if filters == 'all':
                num_filters = np.shape(dataExtr)[1] - 1 # including unfiltered
                filters = [i for i in range(num_filters)]
            else:
                num_filters = len(filters)
            for j in range(num_filters):
                if filters[j] > 0:
                    if print_info:
                        print("   Filter " + str(filters[j]))
                if crossCorr == False:
                    if filters[j] == 0:
                        Processed_list = calc_g_processed_list(t0, [1], None, None, data_macrotime, filters[j], split,
                                                               accuracy, taumax, perform_coarsening, logtau, min_step,
                                                               n_chunks, parallel_prefer, use_cython)
                    else:
                        w0 = dataExtr[:, filters[j]+1]
                        Processed_list = calc_g_processed_list(t0, w0, None, None, data_macrotime, filters[j], split,
                                                               accuracy, taumax, perform_coarsening, logtau, min_step,
                                                               n_chunks, parallel_prefer, use_cython)
                else:
                    if filters[j] == 0:
                        Processed_list = calc_g_processed_list(t0, [1], t1, [1], data_macrotime, filters[j], split,
                                                               accuracy, taumax, perform_coarsening, logtau, min_step,
                                                               n_chunks, parallel_prefer, use_cython)
                    else:
                        w0 = dataExtr[:, filters[j]+1]
                        w1 = dataExtr1[:, filters[j]+1]
                        Processed_list = calc_g_processed_list(t0, w0, t1, w1, data_macrotime, filters[j], split,
                                                               accuracy, taumax, perform_coarsening, logtau, min_step,
                                                               n_chunks, parallel_prefer, use_cython)

                if calc_all_xcorr or averaging is not None:
                    c0_all.append(c0)
                    c1_all.append(c1)
                    if idx_corr == 0:
                        n_times = len(Processed_list[0][:,0])
                        g_cross_all = np.zeros((num_filters, n_chunks, n_times, n_ch, n_ch))
                    for chunk in range(n_chunks):
                        g_temp = Processed_list[chunk]
                        g_times = g_temp[:,0]
                        g_cross_all[j, chunk, :, int(c0), int(c1)] = g_temp[:,1]

                else:
                    for chunk in range(n_chunks):
                        g_temp = Processed_list[chunk] / len(list_of_corr)
                        if chunk == 0 and j == 0 and idx_corr_av == 0:
                            # make one object for each correlation, with all chunks and all filters
                            corrs_chunks.append(Correlations_chunks(np.zeros((n_chunks, np.shape(g_temp)[0], 1+num_filters))))

                        if not np.isnan(g_temp).any():
                            corrs_chunks[idx_corr].chunks[chunk, :, 0] += g_temp[:, 0] / num_filters # tau
                            corrs_chunks[idx_corr].chunks[chunk, :, j + 1] += g_temp[:, 1] # G_unfiltered, G_filtered

        if attrname is None or type(attrname) is not str:
            attrname = corrname

        G.add_corr_chunks(attrname, corrs_chunks[idx_corr].chunks)
        G.list_of_g_out.append(attrname)
    
    if calc_all_xcorr or averaging is not None:
        add_cross_all_to_G(G, g_cross_all, g_times, averaging, list_of_g_out, c0_all, c1_all)
    
    if calcAv:
        # calculate average correlation of all detector elements
        for f in range(num_filters):
            # start with correlation of detector 20 (last one)
            Gav = getattr(G, 'det' + str(n_ch-1) + 'F' + str(f) + '_average')
            # add correlations detector elements 0-19
            for det in range(n_ch - 1):
                Gav += getattr(G, 'det' + str(det) + 'F' + str(f) + '_average')
            # divide by the number of detector elements to get the average
            Gav = Gav / n_ch
            # store average in G
            setattr(G, 'F' + str(f) + '_average', Gav)
    
    return G


def calc_g_processed_list(t0, w0, t1, w1,
                          data_macrotime,
                          filters,
                          split,
                          accuracy,
                          taumax,
                          perform_coarsening,
                          logtau,
                          min_step,
                          n_chunks,
                          parallel_prefer,
                          use_cython=True):
    if use_cython:
        try:
            from correlation_kernels import atimes_2_corr
            print('using cython')
        except:
            from .atimes2corr import atimes_2_corr
        corr_function = atimes_2_corr
    else:
        from .atimes2corr import atimes_2_corr
        corr_function = atimes_2_corr

    if parallel_prefer != "sequential":
        import multiprocessing
        from joblib import Parallel, delayed
        if t1 is not None:
            processed_list = Parallel(n_jobs=multiprocessing.cpu_count() - 1,
                                      prefer=parallel_prefer)(delayed(parallel_gx)(t0, w0, t1, w1, data_macrotime,
                                                                                  filters, split, accuracy,
                                                                                  taumax, perform_coarsening,
                                                                                  logtau, min_step, chunk, corr_function)
                                                              for chunk in list(range(n_chunks)))
        else:
            processed_list = Parallel(n_jobs=multiprocessing.cpu_count() - 1,
                                       prefer=parallel_prefer)(delayed(parallel_g)(t0, w0, data_macrotime,
                                                                                   filters, split, accuracy,
                                                                                   taumax, perform_coarsening,
                                                                                   logtau, min_step, chunk, corr_function)
                                                               for chunk in list(range(n_chunks)))
    else:
        if t1 is not None:
            processed_list = [parallel_gx(t0, w0, t1, w1, data_macrotime, filters, split, accuracy, taumax, perform_coarsening, logtau, min_step, chunk, corr_function)
                              for chunk in list(range(n_chunks))]
        else:
            processed_list = [parallel_g(t0, w0, data_macrotime, filters, split, accuracy, taumax, perform_coarsening, logtau, min_step, chunk, corr_function)
                              for chunk in list(range(n_chunks))]

    return processed_list


def parallel_g(t0, w0, macrotime, filter_number, split, accuracy, taumax, perform_coarsening, logtau, min_step, chunk, corrfunction):
    tstart = chunk * split / macrotime
    tstop = (chunk + 1) * split / macrotime
    tchunk = t0[(t0 >= tstart) & (t0 < tstop)]
    tchunkN = tchunk - tchunk[0]
    if filter_number == 0:
        # no filter
        Gtemp = corrfunction(tchunkN, tchunkN, [1], [1], macrotime, accuracy, taumax, perform_coarsening, logtau, min_step=min_step)
    else:
        # filters
        wchunk = w0[(t0 >= tstart) & (t0 < tstop)].copy()
        Gtemp = corrfunction(tchunkN, tchunkN, wchunk, wchunk, macrotime, accuracy, taumax, perform_coarsening, logtau, min_step=min_step)
    return(Gtemp)


def parallel_gx(t0, w0, t1, w1, macrotime, filter_number, split, accuracy, taumax, perform_coarsening, logtau, min_step, chunk, corrfunction):
    tstart = chunk * split / macrotime
    tstop = (chunk + 1) * split / macrotime
    tchunk0 = t0[(t0 >= tstart) & (t0 < tstop)]
    tchunk1 = t1[(t1 >= tstart) & (t1 < tstop)]
    # normalize time by sutracting first number
    tN = np.min([tchunk0[0], tchunk1[0]])
    tchunk0 = tchunk0 - tN
    tchunk1 = tchunk1 - tN
    if filter_number == 0:
        # no filter
        Gtemp = corrfunction(tchunk0, tchunk1, [1], [1], macrotime, accuracy, taumax, perform_coarsening, logtau, min_step=min_step)
    else:
        # filters
        wchunk0 = w0[(t0 >= tstart) & (t0 < tstop)].copy()
        wchunk1 = w1[(t1 >= tstart) & (t1 < tstop)].copy()
        Gtemp = corrfunction(tchunk0, tchunk1, wchunk0, wchunk1, macrotime, accuracy, taumax, perform_coarsening, logtau, min_step=min_step)
    return(Gtemp)


def convert_crossall_to_list_of_g(n_ch, start_ch=0):
    """
    Convert the string "crossAll" to a list of all crosscorrelations to calculate

    Parameters
    ----------
    n_ch : int
        Number of channels.

    Returns
    -------
    list_of_g : list of strings
        ["x0000", "x0001", ..., "x2525"].

    """
    list_of_g = []
    for i in range(n_ch):
        if i < start_ch:
            continue
        str_i = ""
        if i < 10:
            str_i += "0"
        str_i += str(i)
        for j in range(n_ch):
            if j < start_ch:
                continue
            str_j = ""
            if j < 10:
                str_j += "0"
            str_j += str(j)
            list_of_g.append("x" + str_i + str_j)
    return list_of_g


def extract_atimes_for_corr(data, corr, split, print_info=True):
    crossCorr = False
    dataExtr1 = None
    c0 = None
    c1 = None
    if type(corr) == int:
        # autocorrelation single channel
        dataExtr = getattr(data, 'det' + str(corr))
        t0 = dataExtr[:, 0]
        t1 = None
        corrname = 'det' + str(corr)
    elif corr[0] == 'x':
        # cross-correlation two channels, e.g., x0412 between 4 and 12
        c0 = corr[1:3] # first channel
        c1 = corr[3:5] # second channel
        if print_info:
            print("Extracting photons channels " + c0 + " and " + c1)
        dataExtr = getattr(data, 'det' + str(int(c0)))
        t0 = dataExtr[:, 0]
        dataExtr1 = getattr(data, 'det' + str(int(c1)))
        t1 = dataExtr1[:, 0]
        corrname = corr
        crossCorr = True
    elif corr[0] == 'C' or corr[0] == 'S':
        # crosscorrelation custom sum of channels
        xpos = np.max([corr.find('X'), corr.find('x')])
        if xpos > -1:
            if print_info:
                print('Calculating crosscorrelation custom sum')
            dataExtr = extract_spad_photon_streams(data, corr[0:xpos])
            dataExtr1 = extract_spad_photon_streams(data, 'C' + corr[xpos+1:])
        else:
            if print_info:
                print('Calculating autocorrelation custom sum')
            dataExtr = extract_spad_photon_streams(data, corr)
            dataExtr1 = dataExtr
        t0 = dataExtr[:, 0]
        t1 = dataExtr1[:, 0]
        corrname = corr
        crossCorr = True
    else:
        if print_info:
            print("Extracting photons")
        dataExtr = extract_spad_photon_streams(data, corr)
        t0 = dataExtr[:, 0]
        t1 = None
        corrname = corr
    
    try:
        data_macrotime = data.macrotime
    except:
        data_macrotime = 1e-12
    duration = atimes_data_2_duration(data, macrotime=data_macrotime, subtract_start_time=False)
    Nchunks = int(np.floor(duration / split))
    
    return t0, t1, corrname, crossCorr, dataExtr, dataExtr1, c0, c1, duration, Nchunks, data_macrotime


def calc_average_correlation(G):
    # Get list of "root" names, i.e. without "_chunk"
    # depricated
    Gfields = list(G.__dict__.keys())
    t = [Gfields[i].split("_chunk")[0] for i in range(len(Gfields))]
    t = list(dict.fromkeys(t))
    for field in t:
        avList = [i for i in Gfields if i.startswith(field + '_chunk')]
        # check if all elements have same dimension
        Ntau = [len(getattr(G, i)) for i in avList]
        avList2 = [avList[i] for i in range(len(avList)) if Ntau[i] == Ntau[0]]
        
        Gtemp = getattr(G, avList2[0]) * 0
        GtempSquared = getattr(G, avList2[0])**2 * 0
        for chunk in avList2:
            Gtemp += getattr(G, chunk)
            GtempSquared += getattr(G, chunk)**2
        
        Gtemp /= len(avList2)
        Gstd = np.sqrt(np.clip(GtempSquared / len(avList2) - Gtemp**2, 0, None))
        
        Gtot = np.zeros((np.shape(Gtemp)[0], np.shape(Gtemp)[1] + 1))
        Gtot[:, 0:-1] = Gtemp # [time, average]
        Gtot[:, -1] = Gstd[:,1] # standard deviation
        
        setattr(G, str(field) + '_average', Gtot)
        
    return G


def add_cross_all_to_G(G, g_cross_all, tau, averaging, list_of_g_out, c0_all=None, c1_all=None, channels_order=None):
    # g_cross_all = [Nf, Nc, tau, c0, c1]:
    # 5D: number of filters, number of chunks, number of time points, number of channels, number of channels
    averaging_list = []
    if averaging is None:
        for i in range(len(c0_all)):
            averaging_list.append([[int(c0_all[i]), int(c1_all[i])]])
    else:
        for av in averaging:
            singleAv = [int(ch_nr) for ch_nr in re.findall(r'\d+', av)]
            single_av_list = [[singleAv[i], singleAv[i + 1]] for i in range(0, len(singleAv), 2)]
            averaging_list.append(single_av_list)
    
    if list_of_g_out is None:
        list_of_g_out = []
        for av in averaging_list:
            corr_av_single_str = 'det'
            for j in range(len(av)):
                corr_av_single_str += str(av[j][0]) + 'x' +  str(av[j][1]) + '+'
            list_of_g_out.append(corr_av_single_str[:-1])
    
    # which curves to average over is defined now and their names are defined
    for i in range(len(averaging_list)):
        list_of_av_single_corr = averaging_list[i]
        c0_idx = []
        c1_idx = []
        for j in range(len(list_of_av_single_corr)):
            c0_idx.append(channels_order.index(list_of_av_single_corr[j][0]))
            c1_idx.append(channels_order.index(list_of_av_single_corr[j][1]))
        g_single_mean = g_cross_all[:, :, :, c0_idx, c1_idx].mean(axis=-1)
        
        # move Nf axis to the end → (Nc, Ng, Nf)
        g_single_mean_reordered = np.transpose(g_single_mean, (1, 2, 0))
        tau_expanded = np.broadcast_to(tau, (g_single_mean.shape[1], g_single_mean.shape[2]))[..., None]
        g_single_mean_final = np.concatenate((tau_expanded, g_single_mean_reordered), axis=-1)
        
        G.add_corr_chunks(list_of_g_out[i], g_single_mean_final)
        G.list_of_g_out.append(list_of_g_out[i])
            