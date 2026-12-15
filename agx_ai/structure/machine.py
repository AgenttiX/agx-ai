"""A device of the structure figure with its specifications, models and runtimes."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Machine:
    """A device in the figure with its specifications, models and runtimes."""

    kind: str  # headset, laptop, desktop or server
    cx: float  # Center x coordinate
    name: tuple[str, bool]  # (title, public), the hostname is shown only in the specs version
    lines: list[tuple[str, bool]]  # (text, public) of the hardware and software, see spec() and pub()
    # (runtime logo, model, generation t/s, prompt processing t/s), the runtime and the speeds may be empty.
    # The models that run on vLLM or OpenVINO are drawn in the color of its runtime tag.
    # A (text, public) line between the models shows e.g. the GPU of the models below it.
    models: list[tuple[str, str, str, str] | tuple[str, bool]]
    screen: list[str]  # Logos of the operating system and the virtualization, shown on the screen of the device
    runtimes: list[tuple[str, str, str]]  # (logo, title, detail) of what runs on the machine

    def public(self) -> Machine:
        """Return the machine without the hostname and the hardware specifications, except for the GPUs."""
        return Machine(
            self.kind, self.cx, self.name if self.name[1] else ("", True), [line for line in self.lines if line[1]],
            [model for model in self.models if len(model) == 4 or model[1]], self.screen, self.runtimes,
        )

    def text_lines(self) -> int:
        """Return the number of text lines below the device, excluding the runtime tags."""
        return (1 if self.name[0] else 0) + len(self.lines) + len(self.models)


def spec(item: str) -> tuple[str, bool]:
    """A title or line shown only in the specs version, e.g. a hostname, the CPU or the RAM."""
    return item, False


def pub(item: str) -> tuple[str, bool]:
    """A title or line shown in both versions, e.g. a laptop model or a GPU."""
    return item, True
