# GitHub Wiki Source

This directory holds the Markdown source pages for the **AutoSegmentor GitHub Wiki**
(`https://github.com/thippeswammy/AutoSegmentor/wiki`).

## Publishing to GitHub Wiki

GitHub creates the underlying `AutoSegmentor.wiki.git` repository the first time a Wiki page is created in the repository's **Wiki** tab on GitHub:

1. Open **https://github.com/thippeswammy/AutoSegmentor/wiki** and click **Create the first page** (save a placeholder `Home` page once).
2. From then on, pushing changes under `wiki/**` to `master` (or manually running the **Sync GitHub Wiki** workflow in GitHub Actions) automatically mirrors every `.md` file here (except this `README.md`) to the live GitHub Wiki.

You can also push manually anytime:

```bash
git clone https://github.com/thippeswammy/AutoSegmentor.wiki.git /tmp/autosegmentor-wiki
cp wiki/*.md /tmp/autosegmentor-wiki/
rm -f /tmp/autosegmentor-wiki/README.md
cd /tmp/autosegmentor-wiki && git add -A && git commit -m "Sync wiki pages" && git push
```
