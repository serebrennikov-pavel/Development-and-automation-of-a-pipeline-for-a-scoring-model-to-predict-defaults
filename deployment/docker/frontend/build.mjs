// Простая сборка статических файлов фронтенда без внешних зависимостей.
import { cpSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const source = "frontend";
const out = join("dist");
mkdirSync(out, { recursive: true });
cpSync(join(source, "index.html"), join(out, "index.html"));
cpSync(join(source, "styles.css"), join(out, "styles.css"));
const js = readFileSync(join(source, "app.js"), "utf8");
const minified = js
  .split("\n")
  .map((line) => line.trim())
  .filter((line) => line.length > 0 && !line.startsWith("//"))
  .join("\n");
writeFileSync(join(out, "app.js"), minified, "utf8");
console.log("Frontend build completed to", out);
