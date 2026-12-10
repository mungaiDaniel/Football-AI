"""Use the operating system's certificate store for HTTPS, so Python trusts what the browser trusts.

On a network that inspects HTTPS (a firewall such as Sophos re-signs certificates with its own CA), Python's
bundled certificates reject every re-signed site. The Windows store holds that CA once IT has installed it.
Verification stays fully on: this only changes where trusted certificates come from. Call once at startup.
"""

import truststore


def use_system_certificates() -> None:
    """Make every ssl context created from now on (httpx, requests) trust the OS certificate store."""
    truststore.inject_into_ssl()
