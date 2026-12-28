"""Morpion validation and historical imports for the shared bounded policy.

Existing configuration decoders and prepared-Dataset readers use these names.
Wire encoding, scheduling and all non-game records have one shared implementation.
"""

from typing import TYPE_CHECKING, Self

from chipiron.bootstrap import bounded_contract as core
from chipiron.bootstrap.bounded_contract import Accepted as Accepted
from chipiron.bootstrap.bounded_contract import Budget as Budget
from chipiron.bootstrap.bounded_contract import Comparison as Comparison
from chipiron.bootstrap.bounded_contract import Context as Context
from chipiron.bootstrap.bounded_contract import ContractError as ContractError
from chipiron.bootstrap.bounded_contract import ControlRecord as ControlRecord
from chipiron.bootstrap.bounded_contract import Debt as Debt
from chipiron.bootstrap.bounded_contract import Disposition as Disposition
from chipiron.bootstrap.bounded_contract import Job as Job
from chipiron.bootstrap.bounded_contract import JobRecord as JobRecord
from chipiron.bootstrap.bounded_contract import Opportunity as Opportunity
from chipiron.bootstrap.bounded_contract import Population as Population
from chipiron.bootstrap.bounded_contract import Record as Record
from chipiron.bootstrap.bounded_contract import Ref as Ref
from chipiron.bootstrap.bounded_contract import Reservation as Reservation
from chipiron.bootstrap.bounded_contract import Retirement as Retirement
from chipiron.bootstrap.bounded_contract import Source as Source
from chipiron.bootstrap.bounded_contract import State as State
from chipiron.bootstrap.bounded_contract import encode_record as encode_record
from chipiron.bootstrap.bounded_contract import integer as integer
from chipiron.bootstrap.bounded_contract import record_ref as record_ref
from chipiron.bootstrap.bounded_contract import require as require

if TYPE_CHECKING:
    from .bootstrap_args import MorpionBootstrapArgs


class Policy(core.Policy):
    """Keep the existing configuration validation hook local to Morpion."""

    __slots__ = ()

    def validate_supported(self, args: MorpionBootstrapArgs) -> None:
        """Validate the supported Morpion science without changing core policy."""
        from .learning_schedule import validate_supported

        validate_supported(args)


_NATIVE_FILES = (
    "flat.manifest.json",
    "flat.pt",
    "relational.manifest.json",
    "relational.pt",
    "split.json",
)


class Ready(core.Ready):
    """Morpion's existing flat/relational cache inventory, byte-for-byte unchanged."""

    __slots__ = ()

    def __post_init__(self) -> None:
        """Retain the exact Morpion prepared inventory after common checks."""
        super().__post_init__()
        require(
            tuple(name for name, _ in self.files) == _NATIVE_FILES,
            "Incomplete/duplicate native inventory.",
        )


class ReadyRecord(core.ReadyRecord):
    """Decode the Morpion inventory through its stricter adapter constructor."""

    __slots__ = ()

    def __post_init__(self) -> None:
        """Retain strict inventory validation for direct historical constructors too."""
        super().__post_init__()
        Ready.from_metadata(self.payload.to_metadata())

    @classmethod
    def from_metadata(cls, value: object) -> Self:
        """Preserve exact envelope validation and the Morpion inventory check."""
        record = core.ReadyRecord.from_metadata(value)
        return cls(record.context, Ready.from_metadata(record.payload.to_metadata()))


def decode_record(value: object) -> Record:
    """Use game validation only for prepared rows; retain all other wire records."""
    record = core.decode_record(value)
    if isinstance(record, core.ReadyRecord):
        return ReadyRecord.from_metadata(value)
    return record
