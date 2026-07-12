import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "MESSI | Motion Estimation for Soccer Skill Imitation",
  description: "From one recorded penalty kick to a retargeted G1 trajectory in MuJoCo, refined on AMD MI300X.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
