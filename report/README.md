# Worldblox final project report

[Live report](https://worldblox-cs180.vercel.app/) | [Submission PDF](Worldblox-Team-52.pdf) | [Deployment history](https://github.com/Mohammed-A-Amin/worldblox/actions/workflows/publish-report.yml)

## Edit and preview

Edit [site/index.html](site/index.html) for the article, [site/assets/site.css](site/assets/site.css) for styling and [site/assets/report.js](site/assets/report.js) for the walkthrough. Images, videos and downloadable data are in [site/assets](site/assets/). The three smaller HTML pages preserve links from previous editions.

From the repository root, run:

```sh
python3 -m http.server 8000 --directory report/site
```

Open http://localhost:8000/. The report is static HTML and has no build step.

## Publish an update

Push the edit to `main`, or merge a pull request there. The [Publish Worldblox report workflow](https://github.com/Mohammed-A-Amin/worldblox/actions/workflows/publish-report.yml) copies the tracked files in `report/site/` to the public [deployment repository](https://github.com/Mohammed-A-Amin/worldblox-report-deploy). Vercel publishes that repository’s `main` to [worldblox-cs180.vercel.app](https://worldblox-cs180.vercel.app/). The workflow can also be run manually on `main`. To roll back a report edit, revert it in this repository and push the revert.

Keep drafts and private data outside `report/site/`. The deployment repository contains the public report only. Teammates edit this repository so the next publication includes their work. The original Sites link in the submission PDF forwards to Vercel.

## Hosting settings

The Vercel project is `worldblox-cs180` in the personal coursework account. It uses the deployment repository root, framework preset **Other**, an empty build command and output directory `.`. GitHub Actions uses the `REPORT_MIRROR_DEPLOY_KEY` secret to write only to the deployment repository. Report editors need their existing GitHub access.

The [legacy address handler](hosting/legacy-site.mjs) preserves paths and query strings when redirecting from Sites. It is only needed if the production hostname changes.
