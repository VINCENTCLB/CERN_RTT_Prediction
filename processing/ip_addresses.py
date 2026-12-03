"""Group IPv4 addresses by /16 and IPv6 addresses by /24."""

import ipaddress

import pandas as pd


class IpPrefixes:
    def __init__(self):
        """Set one prefix length for each IP version."""
        self.bits = {4: 16, 6: 24}

    def for_address(self, address):
        """Get the IP version and its network prefix."""
        ip = ipaddress.ip_address(address)
        network = ipaddress.ip_network(f"{address}/{self.bits[ip.version]}", strict=False)
        return ip.version, str(network)

    def table(self, addresses):
        """Make one prefix row for each input address."""
        rows = []
        for address in addresses:
            version, prefix = self.for_address(address)
            rows.append((address, version, prefix))
        return pd.DataFrame(rows, columns=["ip", "version", "prefix"])
