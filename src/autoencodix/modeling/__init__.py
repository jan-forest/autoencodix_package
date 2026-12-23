from ._layer_factory import LayerFactory
from ._vanillix_architecture import VanillixArchitecture
from ._varix_architecture import VarixArchitecture
from ._ontix_architecture import OntixArchitecture
from ._imagevae_architecture import ImageVAEArchitecture
from ._classifier import Classifier
from ._maskix_architecture import MaskixArchitectureVanilla
from ._imgfast_architecture import ImageVAEFastArchitecture
from ._volumevae_architecture import VolumeVAEArchitecture
from ._volfast_architecture import VolumeVAEFastArchitecture
from ._pertubix_architecture import PertubixArchitecture

# test done
__all__ = [
    "LayerFactory",
    "VanillixArchitecture",
    "VarixArchitecture",
    "OntixArchitecture",
    "ImageVAEArchitecture",
    "Classifier",
    "MaskixArchitectureVanilla",
    "ImageVAEFastArchitecture",
    "VolumeVAEArchitecture",
    "VolumeVAEFastArchitecture",
    "PertubixArchitecture",
]
