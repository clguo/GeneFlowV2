# GeneFlowV2 — project page

Static project page for **GeneFlowV2: RNA-Controllable Histology Generation and Counterfactual Editing** (ICLR 2027).

No build step: plain HTML/CSS/JS. Fonts and KaTeX load from public CDNs.

## Deploy on GitHub Pages

1. Push the contents of this folder to the root of a repository (e.g. `GeneFlowV2` or a `gh-pages` branch).
2. Repository **Settings → Pages → Build and deployment → Deploy from a branch**, pick the branch and `/ (root)`.
3. The page will be served at `https://<user>.github.io/<repo>/`.

`.nojekyll` is included so GitHub serves the `static/` folder as-is.

## Local preview

```bash
python3 -m http.server 8000
```
then open http://localhost:8000.

## Editing

- **Links:** the hero buttons in `index.html` point to OpenReview (Paper) and https://github.com/clguo/GeneFlowV2 (Code). Add `data-soon="true"` to a button to show it as "coming soon".
- **Numbers:** all table values live at the top of `static/js/main.js` (`MAIN`, `CTRL`).
- **Images:** full figures in `static/img/figures/`, interactive tiles in `static/img/tiles/` (cropped from the paper figures).
