import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const htmlPath = path.resolve("web/index.html");
const html = fs.readFileSync(htmlPath, "utf8");
const scripts = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)];

if (scripts.length === 0) {
  throw new Error("No inline scripts found in web/index.html");
}

for (const [index, match] of scripts.entries()) {
  new vm.Script(match[1], {
    filename: `web/index.html#script-${index + 1}`,
  });
}

console.log(`Frontend lint passed: ${scripts.length} inline script block checked.`);
