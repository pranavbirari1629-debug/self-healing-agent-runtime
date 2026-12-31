import type { Metadata } from "next";
import "./globals.css";
export const metadata: Metadata = {
  title: "SHAR · Self-Healing Agent Runtime",
  description:
    "Run tools, inspect decisions, and test safe recovery. A task workspace by Pranav Birari.",
  icons: { icon: "/favicon.svg" },
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
