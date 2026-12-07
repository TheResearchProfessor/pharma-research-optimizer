# Publish this prepared repository

The repository is local. No remote repository or public upload is created by preparation.
Choose your GitHub account/organization and public/private visibility before uploading.

1. Review LICENSE and CITATION.cff; replace the collective contributor name if desired.
2. Confirm no private data or credentials are staged (`git status`, `git diff --cached`).
3. On GitHub, create an empty repository named `pharma-research-optimizer`, with no
   generated README, license or gitignore (these files already exist).
4. From this project directory, run:

```powershell
# If this download does not include .git:
git init -b main
git add .
git commit -m "Initial tested pharmaceutical research core"
git remote add origin https://github.com/YOUR-ACCOUNT/pharma-research-optimizer.git
git push -u origin main
```

If Git requests an identity, set your own name and email with `git config user.name`
and `git config user.email` in this repository before committing. Preparation does
not invent an author identity or change your global Git settings.

If a local commit already exists, skip `git init`, `git add` and `git commit`.
GitHub Actions will run the OS/Python matrix after push. These hosted jobs have
not run merely because local tests passed. Do not advertise unverified platforms.
Set branch protection and review rules appropriate to your research group.
