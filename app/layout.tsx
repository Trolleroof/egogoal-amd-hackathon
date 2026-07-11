import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "MESSI | Motion Estimation for Soccer Skill Imitation",
  description: "From a real penalty kick to a humanoid scoring in MuJoCo, tuned on AMD MI300X.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
