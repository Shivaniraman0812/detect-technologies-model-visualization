# From your first VS Code window to a GitHub submission

**Prepared for Shivani Raman** · Final-year college project

Start here if you have never run Python. By the end, you will have generated a heatmap on your computer, checked it, and shared the source and the result. The main instructions use Windows and PowerShell. The macOS and Linux commands are in step 4.

## 1. Set up your computer

1. Install **Visual Studio Code**. This is the editor where you will read and write the code. [Download VS Code](https://code.visualstudio.com/download)
2. On Windows, install the **Python install manager** from Python.org. Open **PowerShell** from the Start menu. Run `py install 3.11` to install the version used in this guide. If you already have Python 3.11, you can skip the installation. [Python for Windows](https://www.python.org/downloads/windows/)
3. Install **Git**. Keep Git Credential Manager selected if the installer offers it. Git records your changes on your computer. GitHub hosts a copy that you can share. [Download Git](https://git-scm.com/downloads)
4. Open VS Code. Click **Extensions** in the left sidebar, search for **Python**, and install the extension published by **Microsoft**. [VS Code’s Python tutorial](https://code.visualstudio.com/docs/python/python-tutorial)
5. Create or sign in to the GitHub account that you want to use for this submission. [GitHub](https://github.com/)

## 2. Open the source files in VS Code

Download the project ZIP, right-click it in File Explorer, select **Extract All**, and choose a location you can find again, such as Documents. In VS Code choose **File → Open Folder**. Select the extracted folder that directly contains `visualize.py` and `requirements.txt`. Click **Select Folder**. The files should now appear in the left-hand **Explorer** panel.

| File or folder | What you use it for |
| --- | --- |
| `README.md` | The short technical explanation for the assignment reviewer. Open it and press **Ctrl+Shift+V** for a formatted preview. |
| `visualize.py` | The complete program. Its functions load the classifier, calculate a class-specific heatmap, draw it on the photograph, and check the result. |
| `outputs/` | The reference overlay and validation report. Your sample run recreates them. |
| `requirements.txt` | The list Python uses to install the project's dependencies. |
| `examples/` | The bundled input, `grace_hopper.jpg`, used for the first run. |
| `tests/` | Small checks that you run after installing the dependencies. |
| `.gitignore` | The rules that keep your local environment and temporary files out of your Git commit. |

**If you want to create each file yourself**

Keep the extracted project open for reference. Choose **File → New Window**, then **File → Open Folder → New Folder** and name the new folder `Shivani-Raman-ViT`. In its Explorer, use **New File** and **New Folder** to reproduce the supplied file names and directory structure. For each source or text file, copy its complete contents from the extracted copy, paste them into the matching new file, and press **Ctrl+S**. Copy image files through File Explorer so their original bytes are preserved. Check that `.gitignore` is included. Continue in **one** project folder for all remaining steps.

## 3. Create the Python environment on Windows

Choose **Terminal → New Terminal** in VS Code. A terminal is the panel where you type commands. Paste **one line at a time**, press **Enter**, and wait for the prompt to return. Copy only the text inside the command boxes. In a PowerShell terminal the prompt usually begins with `PS`.

```powershell
py -3.11 --version
git --version
dir
```

You should see `Python 3.11.x`, a Git version, and a directory listing containing `visualize.py`. If you see just another folder with the project name, reopen that inner folder in VS Code.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__)"
```

The first line creates a private Python installation for this project in `.venv`. The next two install the tools the program uses. The last line should print a PyTorch version. These commands call your project's Python directly, so you can run them even if PowerShell blocks activation scripts.

Press **Ctrl+Shift+P**, type **Python: Select Interpreter**, and choose the one containing `.venv`. If needed, choose **Enter interpreter path** and browse to `.venv\Scripts\python.exe` inside the project. Go directly to step 5.

## 4. Set up on an Apple silicon Mac or Linux instead

Install Python 3.11 and Git for your system, open the project folder in VS Code, and choose **Terminal → New Terminal**. On a Mac, the pinned PyTorch build requires Apple silicon and native ARM64 Python. Check **Apple menu → About This Mac** for the chip type. [Available PyTorch builds](https://pypi.org/project/torch/2.8.0/#files)

Run these commands in that terminal.

```bash
python3.11 --version
git --version
python3.11 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -c "import torch; print(torch.__version__)"
```

On Linux you can use the CPU-only package index to save disk space. Use this line **in place of** the requirements installation line above.

```bash
./.venv/bin/python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
```

Select `.venv/bin/python` with **Python: Select Interpreter**. For every Windows command in the remaining steps, replace `.\.venv\Scripts\python.exe` with `./.venv/bin/python`. Git commands are the same. Use **Cmd+S** to save on macOS.

## 5. Edit and run your first line of project code

Click `visualize.py` in the Explorer. Inside `main()`, find the line that starts with `batch = weights.transforms()`. Add the `print` line immediately above it, as shown. Both lines start with four spaces. This tells Python they belong to the same function.

```python
    print(f"Original photo: {image.width} x {image.height} pixels")
    batch = weights.transforms()(image).unsqueeze(0)
```

Press **Ctrl+S**. Your new line tells Python to display the width and height of the loaded photo. In the **terminal** run the program on the bundled picture.

```powershell
.\.venv\Scripts\python.exe visualize.py
```

Keep the terminal open while TorchVision downloads the pretrained ViT-B/16 weights on the first run (about 330 MiB). The weights are the numbers the model learned during training. Later runs reuse the local copy. A CPU is sufficient.

Look for `Original photo: 512 x 600 pixels` to confirm that your edit ran. Once the command finishes, read the predicted class in the terminal. On the bundled sample the reference run predicted **military uniform** at 66.59%. In VS Code expand **outputs** and click **overlay.png**. Open `examples/grace_hopper.jpg` in a second tab. First locate the strongest highlight on the overlay, then look at what occupies that spot in the photograph.

Read `visualize.py` starting at `main()`. Follow the photo into `explain()`, which captures the features entering the last attention block and measures how changing them would affect the predicted class score. In `patch_scores()`, one score is calculated for each 16 × 16 region of the model input. In `make_overlay()`, these scores determine how strongly each visible region is colored. Step 6 shows how `check_occlusion()` tests the result.

To try a different photo, put a JPG or PNG in the project folder. For a file named `my photo.jpg`, run the command below. The quotation marks let the space in the name work. The `--output-dir my-results` option keeps this result in a separate folder, so you can compare it with the bundled example later.

```powershell
.\.venv\Scripts\python.exe visualize.py --image "my photo.jpg" --output-dir my-results
```

## 6. Check that the project works

Run the automated checks, then generate the default picture with validation enabled.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe visualize.py --validate
```

The test command should end with **OK**. The second command writes `outputs/overlay.png` and `outputs/validation.json`. Open the JSON file in VS Code. The program measures the original predicted class’s raw score (its *logit*), covers the 20 highest-scoring image patches and measures it again, then repeats with the 20 lowest-scoring patches on a fresh copy of the same image. A bigger score drop after covering the highest-scoring patches supports the map for this particular image. If the comparison goes the other way, report what happened. The score changes depend on the image.

Before moving on, check that you can explain one observation in your own words. For example, fill in “The model predicted ___. The strongest highlight was over ___. Covering the highest-scoring patches changed that class’s score by ___.” Use the class, feature, and change from your actual run.

## 7. Save your first Git commit

In the same project terminal, run these commands. Use the name and email of the person making the commit. The name below is ready for Shivani’s own commit. If you are preparing the project for her and making the commit yourself, enter your own name. Replace the email placeholder with the committing person’s address. Your GitHub account settings under **Emails** show a GitHub-provided private email address you can use for commits if you prefer.

```bash
git init -b main
git config user.name "Shivani Raman"
git config user.email "YOUR-GIT-COMMIT-EMAIL"
git add .
git status
```

Read the list under **Changes to be committed**. Confirm that the source, README, requirements, tests, example photo, and both files in `outputs/` are present. Leave your `.venv`, private photos, and personal files out of this upload. If you added `my photo.jpg` just for practice, move it outside this folder and run `git add -A` and `git status` again. Then save the snapshot.

```bash
git commit -m "Add pretrained ViT visualization and validation"
```

## 8. Push the commit to GitHub

1. Sign in on GitHub and choose **+ → New repository**. Name the repository `vit-visualization`. Choose the visibility requested by your evaluator. If it is private, give the evaluator access before submitting.
2. Leave the options for adding a README, license and .gitignore empty. You already have the local project ready. Click **Create repository**. [GitHub’s guide to importing a local project](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)
3. On the new repository page, choose **HTTPS** under **Quick setup** and copy the repository URL. In VS Code's terminal enter the commands below, replacing the whole example URL with **your copied URL**.

```bash
git remote add origin https://github.com/YOUR-USERNAME/vit-visualization.git
git remote -v
git push -u origin main
```

`origin` is the nickname for your GitHub repository. Check that `git remote -v` shows your own account. If Git opens a browser sign-in, sign in and authorize Git Credential Manager, then return to VS Code. If Git only shows a password prompt, configure a credential helper using GitHub’s instructions and retry the push. [GitHub sign-in with Git Credential Manager](https://docs.github.com/en/get-started/git-basics/caching-your-github-credentials-in-git)

Refresh the GitHub repository page. Confirm that it shows branch **main**, your commit, and the rendered README. Open **outputs → overlay.png** and check that the result displays online. Open **outputs → validation.json** and check that the scores are present. Submit the repository page URL, such as `https://github.com/YOUR-USERNAME/vit-visualization`. If the evaluator requests a ZIP, use **Code → Download ZIP** from that same page.

For a later change, save the edited file in VS Code, rerun the relevant tests, and use these three commands. Choose a message that describes your actual change.

```bash
git add .
git commit -m "Clarify how to read the example heatmap"
git push
```

## If something goes wrong

| What you see | What to do |
| --- | --- |
| Windows cannot find `py` or `git` | Finish installing that tool, close and reopen VS Code, and run the version check again. |
| Python says it cannot open `visualize.py` or `requirements.txt` | Use **File → Open Folder** to select the folder containing both files. Open a new terminal there. |
| `No module named torch` | Use the exact `.venv` Python command from step 3 or 4 to install the requirements and run the script. |
| Model download fails | Check your internet connection and rerun the same command. Wait for the download to finish. |
| `remote origin already exists` | Run `git remote -v`. If the URL is yours, go straight to `git push -u origin main`. If you entered a typo, correct it with `git remote set-url origin YOUR-COPIED-URL`. |
| GitHub shows `Repository not found` | Check that the repository was created, the URL matches it, and you signed in using the account that owns it or has write access. |