"""Compatibility imports for the Integer tutorial's shared immutable artifact owner."""

# These public aliases retain the existing Integer tests and contributor imports.
# pylint: disable=useless-import-alias,unused-import

from chipiron.bootstrap.compact.artifacts import MAX_BYTES as MAX_BYTES
from chipiron.bootstrap.compact.artifacts import ROOT_NAME as ROOT_NAME
from chipiron.bootstrap.compact.artifacts import is_owned as is_owned
from chipiron.bootstrap.compact.artifacts import ownership as ownership
from chipiron.bootstrap.compact.artifacts import put_bytes as put_bytes
from chipiron.bootstrap.compact.artifacts import put_json as put_json
from chipiron.bootstrap.compact.artifacts import read_bytes as read_bytes
from chipiron.bootstrap.compact.artifacts import read_json as read_json
from chipiron.bootstrap.compact.artifacts import root_digest as root_digest
