# SPDX-License-Identifier: Apache-2.0
"""Certificates and kubeconfig files of the lab cluster. All keys live in the private tmpfs of the lab."""
from __future__ import annotations

import datetime
import ipaddress
import json
import os
import pathlib

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID


def _write(path: pathlib.Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


def _pem_key(key) -> bytes:
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption())


class PKI:
    """One certificate authority. `issue` makes a key pair: the common name is the user, the organization the group."""

    def __init__(self, folder: pathlib.Path):
        self.dir = pathlib.Path(folder)
        self.dir.mkdir(parents=True, mode=0o700)
        self.key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "ros-k8s-lab")])
        ski = x509.SubjectKeyIdentifier.from_public_key(self.key.public_key())
        self.cert = (self._builder(name, name, self.key)
                     .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
                     .add_extension(ski, critical=False)
                     .add_extension(x509.KeyUsage(True, False, False, False, False, True, True, False, False), True)
                     .sign(self.key, hashes.SHA256()))
        _write(self.dir / "ca.crt", self.cert.public_bytes(serialization.Encoding.PEM))
        _write(self.dir / "ca.key", _pem_key(self.key))
        sa = rsa.generate_private_key(public_exponent=65537, key_size=2048)     # signs the service account tokens
        _write(self.dir / "sa.key", _pem_key(sa))
        _write(self.dir / "sa.pub", sa.public_key().public_bytes(serialization.Encoding.PEM,
                                                                 serialization.PublicFormat.SubjectPublicKeyInfo))

    @staticmethod
    def _builder(subject, issuer, key):
        now = datetime.datetime.now(datetime.timezone.utc)
        return (x509.CertificateBuilder().subject_name(subject).issuer_name(issuer).public_key(key.public_key())
                .serial_number(x509.random_serial_number())
                .not_valid_before(now - datetime.timedelta(minutes=5))
                .not_valid_after(now + datetime.timedelta(days=2)))

    def issue(self, file: str, user: str, groups: tuple[str, ...] = (), hosts: tuple[str, ...] = ()) -> None:
        key = ec.generate_private_key(ec.SECP256R1())
        subject = x509.Name([x509.NameAttribute(NameOID.ORGANIZATION_NAME, g) for g in groups]
                            + [x509.NameAttribute(NameOID.COMMON_NAME, user)])
        sans = []
        for h in hosts:
            try:
                sans.append(x509.IPAddress(ipaddress.ip_address(h)))
            except ValueError:
                sans.append(x509.DNSName(h))
        b = (self._builder(subject, self.cert.subject, key)
             .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
             .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(self.key.public_key()), False)
             .add_extension(x509.KeyUsage(True, False, False, False, False, False, False, False, False), True)
             .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH, ExtendedKeyUsageOID.SERVER_AUTH]),
                            critical=False))
        if sans:
            b = b.add_extension(x509.SubjectAlternativeName(sans), critical=False)
        cert = b.sign(self.key, hashes.SHA256())
        _write(self.dir / f"{file}.crt", cert.public_bytes(serialization.Encoding.PEM))
        _write(self.dir / f"{file}.key", _pem_key(key))

    def kubeconfig(self, file: str, server: str) -> pathlib.Path:
        """A kubeconfig for the key pair `file`. JSON is valid YAML, so kubectl reads it."""
        cfg = {"apiVersion": "v1", "kind": "Config", "current-context": "lab",
               "clusters": [{"name": "lab", "cluster": {"server": server,
                                                         "certificate-authority": str(self.dir / "ca.crt")}}],
               "users": [{"name": file, "user": {"client-certificate": str(self.dir / f"{file}.crt"),
                                                 "client-key": str(self.dir / f"{file}.key")}}],
               "contexts": [{"name": "lab", "context": {"cluster": "lab", "user": file}}]}
        path = self.dir / f"{file}.kubeconfig"
        _write(path, json.dumps(cfg, indent=1).encode())
        return path
