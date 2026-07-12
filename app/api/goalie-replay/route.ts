import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { promisify } from "node:util";

import { NextResponse } from "next/server";

const run = promisify(execFile);
const LIMIT = 1.58;

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const body = await request.json().catch(() => null);
  const goalieX = Number(body?.goalieX);
  if (!Number.isFinite(goalieX) || Math.abs(goalieX) > LIMIT) {
    return NextResponse.json({ error: "goalieX must be between -1.58 and 1.58" }, { status: 400 });
  }

  try {
    const cwd = process.cwd();
    const localPython = join(cwd, ".venv", "bin", "python");
    const python = process.env.PYTHON_BIN ?? (existsSync(localPython) ? localPython : "python3");
    const { stdout } = await run(python, ["src/goalie_demo.py", "--goalie-x", String(goalieX), "--video"], {
      cwd,
      timeout: 120000,
      maxBuffer: 1024 * 1024,
    });
    const payload = JSON.parse(stdout.trim().split("\n").at(-1) ?? "{}");
    return NextResponse.json({ ...payload, video_url: payload.video_url ? `${payload.video_url}?run=${Date.now()}` : undefined });
  } catch (error) {
    const message = error instanceof Error ? error.message : "MuJoCo CPU replay failed";
    return NextResponse.json({ error: `MuJoCo replay unavailable: ${message}` }, { status: 503 });
  }
}
