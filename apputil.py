from time import time

import numpy as np
import seaborn as sns
from sklearn.cluster import KMeans

# Exercise 2: the numerical columns of seaborn's diamonds dataset (carat,
# depth, table, price, x, y and z)
diamonds = sns.load_dataset("diamonds")
diamonds_numeric = diamonds.select_dtypes(include="number")

# Bonus: number of steps taken by the last call to bin_search()
step_count = 0


def kmeans(X, k):
    '''
    Cluster the rows of `X` into `k` groups with k-means.

    Parameters
    ----------
    X : numpy.ndarray
        Numerical data, shape (n_samples, n_features).
    k : int
        Number of clusters.

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray)
        `centroids`, shape (k, n_features), and `labels`, shape
        (n_samples,), the cluster index of each row of `X`.
    '''
    model = KMeans(n_clusters=k, n_init="auto")
    model.fit(np.asarray(X))
    return model.cluster_centers_, model.labels_


def kmeans_diamonds(n, k):
    '''
    Run `kmeans` with `k` clusters on the first `n` rows of the numerical
    diamonds data.

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray)
        `centroids` and `labels`, as returned by `kmeans`.
    '''
    return kmeans(diamonds_numeric.iloc[:n].to_numpy(), k)


def kmeans_timer(n, k, n_iter=5):
    '''
    Run `kmeans_diamonds(n, k)` `n_iter` times and return the average
    runtime in seconds.
    '''
    runtimes = []
    for _ in range(n_iter):
        start = time()
        _ = kmeans_diamonds(n, k)
        runtimes.append(time() - start)
    return float(np.mean(runtimes))


def bin_search(n):
    '''
    Binary search for the last element of `np.arange(n)` (a worst case,
    since it is never the first middle element checked), counting steps.

    The global `step_count` is reset and then incremented once for every
    assignment, comparison and return, so after a call it holds the number
    of steps that search took.

    Returns
    -------
    int
        The index of the element, or -1 if it isn't found.
    '''
    global step_count
    step_count = 0

    arr = np.arange(n)
    left = 0
    right = n - 1
    x = n - 1
    step_count += 4  # the four assignments above

    while left <= right:
        step_count += 1  # loop condition
        middle = left + (right - left) // 2
        step_count += 1

        # check if x is present at middle
        step_count += 1
        if arr[middle] == x:
            step_count += 1  # return
            return middle

        # if x is greater, ignore the left half
        step_count += 1
        if arr[middle] < x:
            left = middle + 1
        # if x is smaller, ignore the right half
        else:
            right = middle - 1
        step_count += 1  # the assignment to left or right

    step_count += 2  # final loop check and return
    # if we reach here, the element was not present
    return -1
