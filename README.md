# Cooling Issue Analyzer

Streamlit app for diagnosing AC cooling issues from packet-level and day-level CSV exports.

## Run

```powershell
streamlit run app.py
```

## Analysis Rules

- Site, AC, and date controls appear only after both CSVs are uploaded.
- `v1DP` rows are used for telemetry and cooling diagnosis.
- `v1DATA_AC` rows are used for remote/user and algo intervention markers.
- `AUTO`, `IP`, and `IS` system/install events are ignored.
- AC ON is based only on `AC_POWER_STATUS`.
- `INSTANT_CURRENT` is not used in the diagnosis.
- Cooling issues are calculated during store-open hours only.
