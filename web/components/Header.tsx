"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useAuth } from "@/lib/auth";

const PAGES = [
  ["/", "Ask"],
  ["/acts", "The acts"],
  ["/documents", "Documents"],
  ["/results", "Test results"],
] as const;

export function Header() {
  const here = usePathname().replace(/\/$/, "") || "/";
  const { status } = useAuth();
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
      {(status === "in" || status === "out") && (
        <Link href="/account" className="account" aria-current={here === "/account" ? "page" : undefined}>
          {status === "in" ? "Your account" : "Sign in"}
        </Link>
      )}
    </header>
  );
}
