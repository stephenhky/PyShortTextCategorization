Installation
============

PIP
---

Package `shorttext` runs in Python 3.11, 3.12, and 3.13.

To install the package in Linux or OS X, enter the following in the console:

::

   pip install shorttext

It is very possible that you have to do it as root, that you have to add ``sudo`` in
front of the command.

On the other hand, to get the development version on Github, you can install from Github_:

::

    pip install git+https://github.com/stephenhky/PyShortTextCategorization@master


Backend for Keras
-----------------

`shorttext` depends on `keras`_ (``>=3.0.0``), which supports multiple backends (PyTorch_, JAX_, and Tensorflow_) and does not install a backend automatically so that you can choose the one that best fits your environment.

Install at least one supported backend, for example:

::

    pip install torch

or

::

    pip install jax jaxlib

Then configure Keras to use your chosen backend either by setting the ``KERAS_BACKEND`` environment variable before importing `shorttext` / `keras`:

::

    export KERAS_BACKEND="torch"

or by setting ``"backend"`` in ``~/.keras/keras.json``:

::

    {
        "backend": "torch"
    }

Refer to `Configuring your Keras backend <https://keras.io/getting_started/#configuring-your-backend>`_ for more details.

Possible Solutions for Installation Failures
--------------------------------------------

Most developers can install `shorttext` with the instructions above. If the installation fails,
you may try one (or more) of the following:

1. Installing Python-dev by typing:


::

    pip install python3-dev



2. Installing `gcc` by entering

::

    apt-get install libc6



.. _Github: https://github.com/stephenhky/PyShortTextCategorization


Home: :doc:`index`

.. _Numpy: http://www.numpy.org/
.. _SciPy: https://www.scipy.org/
.. _Scikit-Learn: http://scikit-learn.org/stable/
.. _Tensorflow: https://www.tensorflow.org/
.. _PyTorch: https://pytorch.org/
.. _JAX: https://jax.readthedocs.io/
.. _Theano: http://deeplearning.net/software/theano/
.. _CNTK: https://github.com/Microsoft/CNTK/wiki
.. _keras: https://keras.io/
.. _gensim: https://radimrehurek.com/gensim/
.. _Pandas: http://pandas.pydata.org/
.. _snowballstemmer: https://github.com/snowballstem/snowball
.. _Joblib: https://joblib.readthedocs.io/en/latest/