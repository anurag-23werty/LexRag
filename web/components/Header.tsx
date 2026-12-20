"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";

const PAGES = [
  ["/", "Ask"],
  ["/acts", "The acts"],
  ["/documents", "Documents"],
  ["/results", "Test results"],
] as const;

export function Header() {
  const here = usePathname().replace(/\/$/, "") || "/";
  return (
    <header className="top">
      <Link href="/" className="brand">
        LexRAG
      </Link>
      <nav aria-label="Main">
        {PAGES.map(([href, name]) => (
          <Link key={href} href={href} aria-current={here === href ? "page" : undefined}>
            {name}
          </Link>
        ))}
      </nav>
    </header>
  );
}
