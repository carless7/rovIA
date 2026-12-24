# Web app

A static page: a gallery of rover photos, the terrain labelled by the network, and a route planner. Everything runs in
the browser. It only shares the files described in [docs/contract.md](../docs/contract.md) with the training code.

```sh
npm install
npm run dev      # uses dev-data/ while public/gallery, public/model or public/results.json do not exist
npm test         # planner against tests/fixtures, decoding, PNG reader, texts in both languages
npm run build    # type check, build, and size limits
npm run e2e      # drives the build in the installed Edge or Chrome, with dev-data
```

`WEB_DATA=dist npm run e2e` tests the build with the real photos. `scripts/make_dev_data.py` creates `dev-data`.

| To change | Edit |
|---|---|
| Name, repository link, Worker name and domain | `src/site.json` |
| Texts, English and Catalan side by side | `src/strings.json` |
| Terrain colours | `src/colours.json` |
| Response headers and caching | `public/_headers` |

## Decisions

- **One large photo, five sections.** Each section is another way to look at the same photo, and the address (`#doubts`)
  says which one is open. Beside the photo nothing scrolls, and a browser test checks it at seven window sizes.
- **The rover is drawn by our own code** (`src/rover.ts`): simple solids, seen by the same camera as the planner. It is
  the rover that took the photo, smaller than it really is, and in greys, because colour means terrain.
- **PNG files are decoded by our own code** (`src/png.ts`). Reading a canvas back is not exact in every browser, and one
  wrong grey level is a wrong class.
- **Two builds of ONNX Runtime are served.** The usual WebGPU build is over the 25 MiB per file that the host allows,
  so WebGPU uses the smaller JSPI build, and browsers without JSPI use WebAssembly.
- **Nothing is loaded from other sites**, and the headers forbid it.

## Publishing

The page is at [rovia.carles.sh](https://rovia.carles.sh). `cloudflare.config.ts` describes a Worker of its own that only
serves `dist`. Cloudflare is connected to this repository: **every push to `main` is built and published**. Its settings
are in the dashboard, in the Worker `rovia`, under Settings > Build:

| Setting | Value |
|---|---|
| Root directory | `/web` |
| Build command | `npm run build` |
| Deploy command | `npx cf deploy ./dist` |

The Cloudflare CLI needs Node 22.19 or newer, and `.nvmrc` fixes the version that builds the page. This checks everything on your computer, without an account:

```sh
npm run build && npx cf deploy ./dist --dry-run
```
