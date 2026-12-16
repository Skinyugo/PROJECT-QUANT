# Start here: run the order-routing simulation in VS Code

This folder is a complete VS Code project. After a one-time setup it runs fully
offline: no internet, accounts or API keys.

## 1. What you need

* **VS Code**: https://code.visualstudio.com
* **Python 3.10 to 3.13**: https://www.python.org/downloads. On Windows, tick
  "Add python.exe to PATH" in the installer.
* About 1.5 GB of disk space, mostly for PyTorch.

## 2. Open the folder

1. In VS Code: **File > Open Folder...** and choose this `order-routing` folder.
   Open this folder itself, not the repository above it, so VS Code finds the
   run configurations in `.vscode/`.
2. If VS Code asks whether you trust the authors, choose **Yes**.
3. When it suggests the recommended **Python** extensions, click **Install**.

## 3. One-time setup (needs internet once)

Use either option:

* **Terminal > Run Task... > "Set up Python environment"**, or
* in a terminal inside VS Code (**Terminal > New Terminal**):
  * Windows: `.\setup_env.bat`
  * macOS / Linux: `bash setup_env.sh`

This creates a private Python environment in `.venv/`, installs the packages from
`requirements.txt`, and runs the unit tests (you should see `14 passed`).

Then press **Ctrl+Shift+P** (Cmd+Shift+P on a Mac), run **Python: Select
Interpreter**, and choose the one marked `.venv`.

> Alternative: **Ctrl+Shift+P > Python: Create Environment > Venv**, tick
> `requirements.txt`, and VS Code does the setup for you.

From now on you can disconnect from the internet.

## 4. Generate simulated output

Open the **Run and Debug** panel (**Ctrl+Shift+D**), pick a configuration from the
drop-down at the top, and press **F5** (or the green arrow).

| Configuration | What it does | Time |
|---|---|---|
| 1. Simulate one order (default settings) | Buys 3% of daily volume over 2 hours in a normal market, with the RL router and the 6 benchmarks | ~10 s |
| 2. Simulate one order (choose settings) | Asks for market conditions, side, size, duration, scenario number and benchmark | ~10 s |
| 3. Simulate a batch of random orders | Many random orders; average costs with 95% intervals | ~5 s per 100 |
| 4. Open the interactive app in the browser | The same simulator with sliders and charts, in your browser, offline | instant |
| 5. Run the unit tests | 14 tests | ~10 s |
| 6. Quick study | Short version of the whole research pipeline | ~3 min |
| 7. Full study | The complete study behind `results/report.md` | 30-60 min |
| 8. Train a new agent | Trains your own PPO router | ~6 min |
| 9. Simulate one order with my trained agent | Uses the agent from configuration 8 | ~10 s |
| 10. Rebuild the interactive app | Rebuilds `app/order_routing_sim.html` from the study model | ~15 s |

Results print in the terminal and are saved in the **`output/`** folder:

* one order: `output/order_.../`
  * `simulation.png`: six charts (fill speed, price path, fills by venue, cost
    breakdown, venue mix, total cost)
  * `summary.csv`: one row per strategy with every cost component
  * `steps.csv`: every step of every strategy, including the RL router's chosen size,
    venue, style and confidence
* a batch: `output/batch_.../`
  * `batch.png`: chart of the average costs
  * `summary.csv`: average costs
  * `orders.csv`: the cost of every order
* studies: `output/quick_study/` or `output/full_study/`, each with a `report.md`

Click any `.png` or `.csv` in the Explorer to view it. The study and training
configurations write to `output/`, so the committed results in `results/` are never
overwritten.

## 5. The same from a terminal

With the `.venv` interpreter selected, VS Code terminals activate it automatically.

```
python simulate.py
python simulate.py --regime volatile --side sell --size 8 --horizon 90 --seed 7
python simulate.py --batch 300 --regime stressed --compare twap
python simulate.py --help
python open_app.py
```

Options for `simulate.py`:

* `--regime`: `calm`, `normal`, `volatile`, `stressed`, `meme`, `flash`, or `calendar`
  (the 2022-23 test-period mix; batch only)
* `--side`: `buy` or `sell`
* `--size`: percent of daily volume, 1 to 20
* `--horizon`: minutes to complete, 5 to 240
* `--start`: start time as a fraction of the trading day, 0 to 1
* `--seed`: market scenario number; the same number gives the same market
* `--compare`: benchmark, one of `vwap`, `twap`, `pov`, `ac`, `heuristic` or `ml`
* `--batch N`: run N random orders instead of one
* `--model`: a model file you trained
* `--out`: output folder

## Troubleshooting

* **"No module named torch"** (or numpy, pandas...): the `.venv` interpreter isn't
  selected. Run **Python: Select Interpreter** again and pick `.venv`.
* **`setup_env.bat` says Python isn't found**: reinstall Python and tick "Add python.exe
  to PATH", then reopen VS Code.
* **PowerShell blocks scripts**: run `.\setup_env.bat` from **Command Prompt**
  instead, or use the "Set up Python environment" task.
* **The warning about "% of the volume expected"**: the order is too large for its
  time window. Every strategy struggles there; use a smaller size or a longer horizon.

Note: the same scenario number gives a different market in `simulate.py` than in the
browser app, because Python and JavaScript draw different random numbers. The model and
the market rules are identical.
