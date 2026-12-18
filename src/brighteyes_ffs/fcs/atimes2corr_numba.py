import numpy as np
from numba import njit


class Correlations:
    pass


@njit
def time_coarsening(t, w):
    """
    Merge adjacent time bins after integer division by two.

    Requires t to be sorted in ascending order.
    """
    n = len(t)
    out_t = np.empty(n, dtype=t.dtype)
    out_w = np.empty(n, dtype=np.float64)

    if n == 0:
        return out_t, out_w

    count = 0
    current_t = t[0] // 2
    current_w = float(w[0])

    for i in range(1, n):
        next_t = t[i] // 2

        if next_t == current_t:
            current_w += w[i]
        else:
            out_t[count] = current_t
            out_w[count] = current_w
            count += 1

            current_t = next_t
            current_w = float(w[i])

    out_t[count] = current_t
    out_w[count] = current_w
    count += 1

    return out_t[:count], out_w[:count]


@njit
def time_coarsening_all_ch(data):
    """
    Merge rows whose times fall into the same coarsened bin.

    Requires rows to be sorted by the first column.
    """
    n_rows, n_cols = data.shape
    reduced = np.zeros((n_rows, n_cols), dtype=data.dtype)

    if n_rows == 0:
        return reduced

    count = 0
    reduced[0, 0] = data[0, 0] // 2

    for j in range(1, n_cols):
        reduced[0, j] = data[0, j]

    for i in range(1, n_rows):
        coarse_time = data[i, 0] // 2

        if coarse_time != reduced[count, 0]:
            count += 1
            reduced[count, 0] = coarse_time

        for j in range(1, n_cols):
            reduced[count, j] += data[i, j]

    return reduced[:count + 1]


@njit
def generate_list_of_tau_values(taumax, accuracy, min_step, logtau):
    """
    Return tau values as an int64 array in original macrotime units.
    """
    if accuracy <= 0:
        raise ValueError("accuracy must be positive")
    if min_step < 0:
        raise ValueError("min_step must be nonnegative")
    if taumax < 0:
        raise ValueError("taumax must be nonnegative")

    if not logtau:
        return np.arange(int(taumax) + 1, dtype=np.int64)

    # Count values first, then allocate an array of the required size.
    count = 1  # tau = 0
    t = 0
    step = 2 ** min_step

    while t + step <= taumax:
        for _ in range(accuracy):
            next_t = ((t + step) // step) * step
            if next_t > taumax:
                break
            t = next_t
            count += 1
        step *= 2

    tau = np.empty(count, dtype=np.int64)
    tau[0] = 0

    t = 0
    step = 2 ** min_step
    index = 1

    while index < count:
        for _ in range(accuracy):
            next_t = ((t + step) // step) * step
            if next_t > taumax:
                break
            t = next_t
            tau[index] = t
            index += 1
        step *= 2

    return tau


@njit
def atimes_2_corr_single(t0, t1, w0, w1, tau, c):
    """
    Calculate one normalized correlation value.

    t0 and t1 must be sorted and contain unique time bins.
    This preserves the original convention: a match occurs when
    t0[i] == t1[j] + tau.
    """
    if len(t0) == 0 or len(t1) == 0:
        return 0.0

    T = (t0[-1] - t0[0] - tau + 1) * c
    if T <= 0:
        return 0.0

    # Two-pointer intersection of t0 and t1 + tau.
    i = 0
    j = 0
    products = 0.0

    while i < len(t0) and j < len(t1):
        shifted = t1[j] + tau

        if t0[i] < shifted:
            i += 1
        elif t0[i] > shifted:
            j += 1
        else:
            products += w0[i] * w1[j]
            i += 1
            j += 1

    sum0 = 0.0
    for i in range(len(t0)):
        if t0[i] >= tau:
            sum0 += w0[i]

    sum1 = 0.0
    for j in range(len(t1)):
        if t1[j] + tau <= t0[-1]:
            sum1 += w1[j]

    if sum0 == 0.0 or sum1 == 0.0:
        return 0.0

    G = products / T / c
    I0 = sum0 / T
    I1 = sum1 / T

    return G / I0 / I1 - 1.0


@njit
def all_crosscorr_at_tau(data, tau):
    """
    Calculate the cross-correlation matrix at one lag.

    Rows must be sorted by time and each time must occur only once.
    Entry [i, j] correlates late channel i with early channel j.
    """
    n_rows, n_cols = data.shape
    n_ch = n_cols - 1
    result = np.zeros((n_ch, n_ch), dtype=np.float64)

    if n_rows == 0:
        return result

    T = data[-1, 0] - data[0, 0] - tau + 1
    if T <= 0:
        return result

    # Accumulate products for rows whose times differ by tau.
    late = 0
    early = 0

    while late < n_rows and early < n_rows:
        late_time = data[late, 0]
        shifted_early_time = data[early, 0] + tau

        if late_time < shifted_early_time:
            late += 1
        elif late_time > shifted_early_time:
            early += 1
        else:
            for i in range(n_ch):
                late_count = data[late, i + 1]
                for j in range(n_ch):
                    result[i, j] += late_count * data[early, j + 1]
            late += 1
            early += 1

    I0 = np.zeros(n_ch, dtype=np.float64)
    I1 = np.zeros(n_ch, dtype=np.float64)
    last_time = data[-1, 0]

    for row in range(n_rows):
        time = data[row, 0]

        for ch in range(n_ch):
            if time >= tau:
                I0[ch] += data[row, ch + 1]
            if time <= last_time - tau:
                I1[ch] += data[row, ch + 1]

    for i in range(n_ch):
        for j in range(n_ch):
            norm = (I0[i] / T) * (I1[j] / T)

            if norm != 0.0:
                result[i, j] = (result[i, j] / T) / norm - 1.0
            else:
                # Preserves the original all-channel behavior.
                result[i, j] = -1.0

    return result


@njit
def _atimes_2_corr_kernel(
    t0, t1, w0, w1, macro_time, accuracy, taumax,
    perform_coarsening, logtau, min_step,
):
    c = 1

    for _ in range(min_step):
        c *= 2
        t0, w0 = time_coarsening(t0, w0)
        t1, w1 = time_coarsening(t1, w1)

    tau = generate_list_of_tau_values(
        taumax, accuracy, min_step, logtau
    )
    result = np.empty((len(tau), 2), dtype=np.float64)

    for i in range(len(tau)):
        result[i, 0] = tau[i] * macro_time
        result[i, 1] = atimes_2_corr_single(
            t0, t1, w0, w1, tau[i] / c, c
        )

        if perform_coarsening and i != 0 and i % accuracy == 0:
            c *= 2
            t0, w0 = time_coarsening(t0, w0)
            t1, w1 = time_coarsening(t1, w1)

    return result


@njit
def _atimes_2_all_crosscorr_kernel(
    data, macro_time, accuracy, taumax,
    perform_coarsening, logtau, min_step,
):
    c = 1

    for _ in range(min_step):
        c *= 2
        data = time_coarsening_all_ch(data)

    tau = generate_list_of_tau_values(
        taumax, accuracy, min_step, logtau
    )

    n_ch = data.shape[1] - 1
    g_all = np.zeros((n_ch, n_ch, len(tau)), dtype=np.float64)

    for i in range(len(tau)):
        g_all[:, :, i] = all_crosscorr_at_tau(data, tau[i] / c)

        if perform_coarsening and i != 0 and i % accuracy == 0:
            c *= 2
            data = time_coarsening_all_ch(data)

    return tau * macro_time, g_all


def _resolve_taumax(taumax, duration, macro_time):
    if macro_time <= 0:
        raise ValueError("macroTime must be positive")

    if isinstance(taumax, str):
        if taumax != "auto":
            raise ValueError('taumax must be numeric or "auto"')
        return duration / 10.0

    value = float(taumax) / macro_time
    if value < 0:
        raise ValueError("taumax must be nonnegative")
    return value


def _prepare_stream(t, w, name):
    t = np.asarray(t)
    w = np.asarray(w, dtype=np.float64)

    if t.ndim != 1 or len(t) == 0:
        raise ValueError(f"{name} times must be a nonempty 1D array")
    if not np.issubdtype(t.dtype, np.integer):
        raise ValueError(f"{name} times must be integer bin indices")
    if np.any(np.diff(t) <= 0):
        raise ValueError(f"{name} times must be sorted and unique")
    if t[0] < 0:
        raise ValueError(f"{name} times must be nonnegative")

    if w.ndim != 1:
        raise ValueError(f"{name} weights must be a 1D array")

    # Preserve the original convention: a one-element weight array
    # requests unit weights, regardless of its contained value.
    if len(w) == 1:
        w = np.ones(len(t), dtype=np.float64)
    elif len(w) != len(t):
        raise ValueError(f"{name} weights must match the times")

    return np.ascontiguousarray(t, dtype=np.int64), np.ascontiguousarray(w)


def atimes_2_corr(
    t0, t1, w0, w1, macroTime, accuracy=50, taumax="auto",
    perform_coarsening=True, logtau=True, min_step=10,
):
    """
    Return an (N, 2) array of tau values in seconds and correlations.

    Times must be sorted, unique, nonnegative integer bin indices.
    Both streams should use the same time origin.
    """
    t0, w0 = _prepare_stream(t0, w0, "t0")
    t1, w1 = _prepare_stream(t1, w1, "t1")
    max_tau = _resolve_taumax(taumax, t0[-1], macroTime)

    return _atimes_2_corr_kernel(
        t0, t1, w0, w1, float(macroTime), accuracy, max_tau,
        perform_coarsening, logtau, min_step,
    )


def atimes_2_all_crosscorr(
    data, macroTime, accuracy=50, taumax="auto",
    perform_coarsening=True, logtau=True, min_step=0,
):
    """
    Return (tau, g_all), where g_all has shape (n_ch, n_ch, N).

    The first column contains sorted, unique integer time bins;
    remaining columns contain counts or weights.
    """
    data = np.asarray(data)

    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] < 2:
        raise ValueError("data must be a nonempty 2D array with channels")

    times = data[:, 0]
    if np.any(times != np.floor(times)):
        raise ValueError("data times must be integer bin indices")
    if np.any(np.diff(times) <= 0):
        raise ValueError("data times must be sorted and unique")

    # Work on a copy: unlike the original, do not modify the caller's data.
    data = np.array(data, dtype=np.float64, order="C", copy=True)
    data[:, 0] -= data[0, 0]

    max_tau = _resolve_taumax(taumax, data[-1, 0], macroTime)

    return _atimes_2_all_crosscorr_kernel(
        data, float(macroTime), accuracy, max_tau,
        perform_coarsening, logtau, min_step,
    )