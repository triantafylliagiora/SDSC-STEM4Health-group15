# Decode the Bioreactor: SDSC STEM4Health Hackathon (2nd place)

Forecasting 13 days of a CHO cell culture (viable and total cell density, glucose, lactate) from its first measurement and its feeding plan, at the Swiss Data Science Center STEM4Health hackathon, November 2026. Team 15 placed **2nd**; the jury highlighted the mechanistic part of the model and how clearly we explained it.

**Approach.** A mechanistic ODE model draws the curve of each run, and machine learning corrects only its errors. "Soft sensors" turn the feed and volume logs into indirect measurements (for example the substrate level implied by the feeding controller). The final model reached **7.3% MAPE in cross-validation** over 49 labelled batches and **6.81% on the 12 hidden test batches**. A second solution flags unusual batches from the forecast residuals, learning only from normal runs.

![Final model vs measured values on 10 held-out batches](bioreactor_decoding/reports/figures/option_a.png)

### My part (Triantafyllia Giora)

- **Shared data table and frozen split.** Built the batch × day modelling table and joined it to a fixed batch-wise split (39 development batches in 5 folds, 10 holdout, 12 test), so every model in the team was compared on the same batches.
- **Machine-learning model.** Ridge, gradient boosting and XGBoost on a log-ratio-to-mean-curve target (9.6% vs 13.8% MAPE for the naive target). Adding the soft-sensor features brought it to **8.2%** in cross-validation, on par with the team's hybrid v3 (7.70% vs 7.67% on the same folds). It is in the pipeline as [`ml_sensors`](bioreactor_decoding/bioreactor_decoding/modeling/ml_sensors.py).
- **Honest evaluation.** Proposed the rule that a change is kept only if it helps on average *and* in most folds. A blend that looked 0.2 points better in CV did not help on the test set, which is within the noise of 12 batches.
- **Anomaly detection.** Built the residual-based anomaly screen on the final hybrid model and prepared the results and anomaly slides.

The full pipeline, model registry and report are in [`bioreactor_decoding/`](bioreactor_decoding/) (start with its [README](bioreactor_decoding/README.md) and [report](bioreactor_decoding/reports/report.pdf)). Team repository: [SwissDataScienceCenter/SDSC-STEM4Health-group15](https://github.com/SwissDataScienceCenter/SDSC-STEM4Health-group15). The challenge data belong to the organisers and are not included.

---

<details>
<summary>Original hackathon template README</summary>

> The root files (`environment.yml`, `project.toml`, `Brewfile`, `init.d/`) configure the Renku session image.

## Getting started in the SDSC STEM4Health Hackathon

Welcome to the SDSC STEM4Health Hackathon! This git repository is your team's shared codebase: use it to keep your code in sync and under version control.

It contains an `environment.yml` file listing the packages your session starts with, including pandas, numpy, scikit-learn, plotly, transformers and LangChain. Apart from that, the repository is yours: organise it however suits your team.

&nbsp;

## 1. Start working

### 1.1 Launch a session
On your project page, in the **Launchers** section, click the green **Launch** button. Choose **JupyterLab** or **VSCodium**, whichever you prefer.

&nbsp;

### 1.2 Access the input data
Your session has an `input-data` folder with one subfolder per challenge. Use the data for the challenge your team is working on.

> **Note:** Don't commit the input data to the repository. Read it straight from `input-data`.

&nbsp;

### 1.3 Connect to GitHub
To push your work, connect your Renku account to your GitHub account (see the [Renku documentation](https://docs.renkulab.io/)). You already have access to the repository we created for your team. It is cloned into your session automatically.

&nbsp;

### 1.4 Organise your repository
You choose the structure. For example:

```bash
.
├── environment.yml
├── notebooks/
├── src/
├── outputs/
└── README.md
```

Agree on the layout with your team early on. That way everyone knows where to put their files.

&nbsp;

### 1.5 Work with your team using git
Everyone works in their own session and shares work through the repository:

```bash
git pull                        # get your teammates' latest changes
git add <files>
git commit -m "Short description of your change"
git push                        # share your changes
```

Tips:
- Pull before you start working, and push often.
- To avoid conflicts, try not to edit the same notebook as a teammate at the same time.
- Keep large files (data, model weights) out of git in the team-workspace folder.

> **Important:** Anything you don't commit and push is lost when the session shuts down.

&nbsp;

### 1.6 Add or change packages
**Quick test (temporary):** install a package from a terminal or notebook cell:

```bash
pip install <package-name>
```

These packages are lost when the session shuts down.

**Permanent (for the whole team):** add the package to `environment.yml`, then commit and push. Rebuild the session environment from your launcher, and every **new** session will include it.

```yaml
dependencies:
  - pandas
  - <new-conda-package>
  - pip:
      - <new-pip-package>
```

&nbsp;

### 1.7 Use AI coding assistants (optional)
Your session comes with several AI coding assistants. They all run in the terminal:

| Assistant | Command |
|---|---|
| GitHub Copilot CLI | `copilot` |
| Claude Code | `claude` |
| OpenAI Codex CLI | `codex` |
| Pi | `pi` |

1. Open a **Terminal** in your session.
2. Run the command for the assistant you want to use, for example:
   ```bash
   copilot
   ```
3. When prompted, sign in with your own account or API key for that tool. Access and any usage costs go through your own account.

> **Note:** These sign-ins are separate from your Renku login. Sign-ins may not survive a session shutdown, so you might need to sign in again.

&nbsp;

### 1.8 Change your compute resources
If you need more CPU, or more memory or a GPU:

1. **Pause** your session (top-left corner). Your files and changes are kept.
2. From the dropdown on the launcher button, choose **Modify session resources**.
3. Select a larger resource class and confirm.
4. **Resume** the session.

To change the resources for all future sessions, edit the **Default Resource Class** in your launcher (click the pencil icon). To change them for a single new session, use the dropdown next to **Launch** and choose **Custom launch**.

See the [Renku documentation](https://docs.renkulab.io/en/latest/docs/users/compute/guides/select-compute-resources-for-session/) for details.

&nbsp;

## 2. Pause or shut down your session

Sessions keep running when you close your browser. Please free up resources when you finish:

* **Pause session** (top-left corner): your workspace is kept for two weeks. Sessions also pause automatically after 30 minutes of inactivity.

![Pause button](https://raw.githubusercontent.com/SwissDataScienceCenter/renku-outreach/refs/heads/main/tutorial/pause_button.jpeg)

&nbsp;

* **Shut down session** (top-left corner): only work you have **committed and pushed** to the repository is kept. Everything else is lost.

![Shut down button](https://raw.githubusercontent.com/SwissDataScienceCenter/renku-outreach/refs/heads/main/tutorial/shutdown_button.jpeg)

> **Important:** Even paused sessions can end unexpectedly. **Commit and push regularly.**

&nbsp;

## Need help?
Ask the SDSC coordinators or the Renku team on site, or write to `hello@renku.io` with the subject *[SDSC STEM4Health] Your topic*.

</details>
