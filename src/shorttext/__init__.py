
from .utils.kerasmodel_io import configure_keras_backend

configure_keras_backend()

from . import metrics
from . import classifiers
from . import data
from . import generators
from . import spell
from . import stack
from . import utils
