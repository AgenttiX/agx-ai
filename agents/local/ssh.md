## Git and SSH
On this computer, the SSH key used for Git is stored on the TPM.
SSH keys for accessing other computers and servers are stored on YubiKeys (FIDO2).
The YubiKeys require user PIN + touch, and they also provide access to Git as a fallback for the TPM key.
