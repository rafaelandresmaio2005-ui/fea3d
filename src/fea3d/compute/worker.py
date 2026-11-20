"""The compute process: ``python -m fea3d.compute.worker REQUEST.json OUTPUT_FOLDER``.

Runs :func:`~fea3d.compute.pipeline.run_analysis` and writes one JSON object per line on
stdout:

- ``{"event": "progress", "stage": ..., "fraction": 0.4, "message": ...}``
- ``{"event": "done", "safety_factor": [...], "max_displacement": ..., "notes": [...]}``
- ``{"event": "error", "message": ...}`` (exit code 1)

Anything else the libraries print goes to stderr, so stdout stays machine-readable.
"""

import json
import sys
import traceback
from pathlib import Path


def _emit(stream, **event) -> None:
    stream.write(json.dumps(event) + "\n")
    stream.flush()


def main(argv: list[str]) -> int:
    request_path, output = argv
    channel = sys.stdout
    sys.stdout = sys.stderr  # library chatter must not break the event stream
    try:
        from fea3d.compute.pipeline import AnalysisRequest, run_analysis

        request = AnalysisRequest.model_validate_json(Path(request_path).read_text("utf-8"))

        def report(stage: str, fraction: float, message: str) -> None:
            _emit(channel, event="progress", stage=stage, fraction=fraction, message=message)

        result = run_analysis(request, output, report)
        _emit(
            channel,
            event="done",
            safety_factor=list(result.safety_factor),
            max_displacement=result.max_displacement,
            notes=list(result.notes),
        )
        return 0
    except Exception as error:  # every failure goes back to the user as a message
        traceback.print_exc(file=sys.stderr)
        _emit(channel, event="error", message=f"{type(error).__name__}: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
