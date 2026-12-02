# data/

Local data. Everything here except this README and `warehouse/.gitkeep` is git-ignored. Never commit data: it is CRSP data licensed through WRDS.

```
data/
  warehouse/russell1000.duckdb   the warehouse: daily prices, delistings, universe, factors, SIC history (download, see below)
  features/<key>/                feature tables written by `qam data` (arrays .npy + manifest.json)
  targets/<key>/                 target tables written by `qam data`
```

These are the default paths. `QAM_WAREHOUSE` (the warehouse file) and `QAM_DATA_ROOT` (the folder that holds `features/` and `targets/`) move them; see [../docs/PLATFORM.md](../docs/PLATFORM.md#5-settings-environment-variables).

## Getting the warehouse (onboarding)

The source is the MotherDuck database `stock_data` (`md:stock_data`). qam never reads MotherDuck: it reads only the local copy `data/warehouse/russell1000.duckdb`. Team members reach the database through a **restricted share**; only team members covered by the WRDS licence get access.

1. **Get access.** Ask Hào to grant your MotherDuck account access to the share and to send you the share URL (`md:_share/...`). Hào, as the owner, attaches `md:stock_data` directly.
2. **Create a MotherDuck token** (MotherDuck UI → Settings → Access tokens) and put it in your shell environment:
   ```bash
   export motherduck_token=...   # never commit it, never put it in a file in the repo
   ```
3. **Download the database** into this folder, from the repository root and with the project's Python environment active:
   ```bash
   python - <<'EOF'
   import duckdb
   con = duckdb.connect("data/warehouse/russell1000.duckdb")   # new local file, attached as "russell1000"
   con.execute("ATTACH '<share URL or md:stock_data>' AS src") # reads motherduck_token from the environment
   con.execute("COPY FROM DATABASE src TO russell1000")        # physical copy of schemas, tables and views
   con.close()
   EOF
   ```
   If the file already exists, delete it first. `COPY FROM DATABASE` needs an empty target.
   The `md:stock_data` form (the owner's own database) has not been checked here; the owner should confirm it before relying on it.
4. **Check it.** qam reads `silver.v_prices` (`qam data`), and `silver.market_factor` and `silver.security_history` (`qam portfolio`):
   ```bash
   python -c "import duckdb; con = duckdb.connect('data/warehouse/russell1000.duckdb', read_only=True); print(con.sql('SELECT count(*), min(date), max(date) FROM silver.v_prices')); print(con.sql(\"SELECT table_name FROM information_schema.tables WHERE table_schema = 'silver' ORDER BY 1\"))"
   ```
   An older local build lacks `silver.market_factor`; `qam portfolio` then fails.
5. **Build the tables:** `qam data <experiment>`, see [../docs/ONBOARDING.md](../docs/ONBOARDING.md).

## Updating

When the warehouse on MotherDuck changes, delete the local file and download it again (step 3). The table keys include the warehouse file's size and modification time, so the next `qam data` builds new tables on its own; the old ones stay on disk. Rerun `qam data` and `qam train` before `qam portfolio`: it refuses train runs whose tables were built from another warehouse file.

Copying the warehouse to another machine without keeping its modification time has the same effect: new tables there.

There is no clean-up command. A table folder under `features/` or `targets/` can be deleted by hand; a later `qam train` that needs it then asks for `qam data` again.

## Rules

- Keep the MotherDuck share **restricted** to named, WRDS-licensed team members. Never make it unrestricted or send the share URL elsewhere.
- Do not copy the warehouse, the tables or run outputs to other places (shared drives, chat, public buckets).
