// Solves one geometry (per ampere-turn: N = 1) away from the page, so sliders never stutter.
import * as p from "./physics.js";

let net = null;
onmessage = ({ data }) => {
  if (data.net) { net = data.net; return; }
  const g = { ...data.geometry, N: 1 }, coil = new p.Coil(g), zs = p.grid(g);
  const one = p.model1(coil, g, zs), two = p.model2(coil, g, zs);
  const known = p.networkKnows(g);
  postMessage({ key: data.key, zs, lines: p.fieldLines(new p.Coil(g, 8)), one, two, pinn: known ? p.network(net, g, zs) : null });
};
