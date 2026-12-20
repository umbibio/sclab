from sclab import dataset_info
from sclab.dataset.processor import ProcessorCore, schema
from sclab.dataset.processor._codegen import ADATA, call
from sclab.dataset.processor.step import ProcessorStepBase
from sclab.dataset.processor.step._step import declare


class DatasetInfo(ProcessorStepBase):
    """Edit the dataset info: the publication metadata stored in the data.

    A thin wrapper over :func:`sclab.dataset_info.write`. ``info`` (a
    :class:`~sclab.dataset.processor.schema.Data` param, set by an editor or
    ``Session.run("dataset_info", {"info": {...}})``) maps field names to
    values: constants, or for ``obs`` / ``var`` fields a mapping from a
    column, ``{"from": "sample", "map": {"s1": "lung", ...}}``; None removes a
    field. The fields not named are kept. The history records ``info`` as
    given (constants and mappings only, never per-cell values); the generated
    code calls ``sclab.dataset_info.write(adata, info)``. A run shows how many
    fields of the "ready to publish" checklist are present.
    """

    parent: ProcessorCore
    name: str = "dataset_info"
    description: str = "Edit Dataset Info"
    title = "Dataset info"
    lazy_ok = True  # writes obs / var columns and uns keys only

    run_button_description = "Save dataset info"
    params = [
        schema.Data(
            "info",
            "Dataset info",
            help="Fields to set: {name: constant or {'from': column, 'map': {...}}}",
        ),
    ]

    def validate(self, params: dict) -> str | None:
        if not params.get("info"):
            return "Set the dataset info fields to save"
        try:
            dataset_info._prepare(self.parent.dataset.adata, params["info"])
        except ValueError as e:
            return str(e)
        return None

    def tool(self, params: dict) -> str:
        return "Python · sclab.dataset_info.write"

    def to_code(self, params: dict) -> str:
        return call("sclab.dataset_info.write", ADATA, params["info"])

    @staticmethod
    def inputs(params: dict, adata) -> list[dict]:
        return declare(**dataset_info.read_from(params.get("info")))

    @staticmethod
    def outputs(params: dict, adata) -> list[dict]:
        location = dataset_info.written(params.get("info"))
        return [{"location": location}] if location else []

    def function(self, info: dict | None = None):
        adata = self.parent.dataset.adata
        dataset_info.write(adata, info or {})
        checklist = dataset_info.check(adata)
        present = sum(item["status"] == "present" for item in checklist)
        self.update_output(
            f"Saved {len(info or {})} field(s); {present} of {len(checklist)} "
            "fields present (sclab.dataset_info.check)"
        )
        written = dataset_info.written(info)
        if "obs" in written:
            self.broker.publish("dset_metadata_change", self.parent.dataset.metadata)
        if "var" in written:
            self.broker.publish("dset_var_dataframe_change", adata.var)
