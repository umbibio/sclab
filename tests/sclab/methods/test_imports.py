def test_import_cluster():
    from sclab.methods import Cluster  # noqa: F401


def test_import_differentialexpression():
    from sclab.methods import DifferentialExpression  # noqa: F401


def test_import_doubletdetection():
    from sclab.methods import DoubletDetection  # noqa: F401


def test_import_geneexpression():
    from sclab.methods import GeneExpression  # noqa: F401


def test_import_integration():
    from sclab.methods import Integration  # noqa: F401


def test_import_neighbors():
    from sclab.methods import Neighbors  # noqa: F401


def test_import_pca():
    from sclab.methods import PCA  # noqa: F401


def test_import_preprocess():
    from sclab.methods import Preprocess  # noqa: F401


def test_import_qc():
    from sclab.methods import QC  # noqa: F401


def test_import_umap():
    from sclab.methods import UMAP  # noqa: F401


def test_import_guidedpseudotime():
    from sclab.methods import GuidedPseudotime  # noqa: F401


def test_import_transfermetadata():
    from sclab.methods import TransferMetadata  # noqa: F401


def test_import_attachmetadata():
    from sclab.methods import AttachMetadata  # noqa: F401


def test_sclabs_steps_declare_params():
    import sclab.methods

    for attr in sclab.methods.__all__:  # so they all run headless
        obj = getattr(sclab.methods, attr)
        # __all__ also lists register_step/unregister_step and LazyStep
        if isinstance(obj, type) and obj is not sclab.methods.LazyStep:
            assert obj.params, attr
