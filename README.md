# SigMI project page

## serve locally

```bash
python3 -m http.server 8000 --directory . 
```

then open `http://localhost:8000` in browser

## Deploy

Settings → Pages → Source: "GitHub Actions". Every push to `main` runs `.github/workflows/pages.yml`,
which checks out the repo with Git LFS files and publishes it as is (`.nojekyll` keeps Jekyll out).
"Deploy from a branch" does not work here: it would serve the LFS pointer files instead of the data.

Data files under `data/web/` and all images are stored with Git LFS (see `.gitattributes`); run
`git lfs install` once before cloning or committing.
# SigMI
