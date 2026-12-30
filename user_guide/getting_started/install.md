# Install

CTS needs Python 3.10 or newer, on Linux, macOS or Windows. A new environment keeps it apart from your other packages:

```bash
python3 -m venv cts-env          # on Windows: python -m venv cts-env
source cts-env/bin/activate      # on Windows: cts-env\Scripts\activate
pip install clinicaltensorsepsis
cts --version
```

| For all five databases | |
|---|---|
| Memory | 6 GB |
| Disk | 37 GB for the databases as downloaded, and room for the results |
| Time on a laptop | about 9 hours for `cts run` |
| Graphics card | not used |

The data and the labels do not depend on the versions of the libraries.
