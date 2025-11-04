import numpy
import numpy as np
import random


def save(t1, t2, t1ce, label, path):
    np.save(path + '_t1.npy', t1)
    np.save(path + '_t2.npy', t2)
    np.save(path + '_t1ce.npy', t1ce)
    np.save(path + '_label.npy', label)


def cat(a, b):
    y = np.concatenate((a, b), axis=0)
    return y


def Shuffel(t1, t2, t1ce, label):

    random.seed(2024)
    random.shuffle(label)
    random.seed(2024)
    random.shuffle(t1)
    random.seed(2024)
    random.shuffle(t1ce)
    random.seed(2024)
    random.shuffle(t2)

    return t1, t2, t1ce, label


def reshape(data, shuffel=False):

    if shuffel:
        random.seed(2024)
        random.shuffle(data)

    array = np.zeros([0, 128, 128])
    for i in data:
        array = np.concatenate((array, i), axis=0)

    return array


def process_label(label):
    array = np.zeros([0, 1])
    number = []
    for i in label:
        array = np.concatenate((array, np.repeat(i, 8).reshape(8, 1)), axis=0)
        number.append(8)
    return array, np.array(number)
