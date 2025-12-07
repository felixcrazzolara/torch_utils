"""
Contains a function to get a fingerprint of the current machine.
"""

import getpass
import hashlib
import platform
import uuid


def get_machine_fingerprint() -> str:
    """
    Returns a fingerprint of the current machine.
    """
    info = (
        platform.system(),
        platform.machine(),
        platform.processor(),
        str(uuid.getnode()),
        getpass.getuser()
    )
    return '|'.join(info)
