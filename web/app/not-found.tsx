import Link from "next/link";

export default function NotFound() {
  return (
    <main id="main" className="sheet">
      <h1>This page doesn’t exist</h1>
      <p>
        The link may be old. <Link href="/">Ask a question</Link> or <Link href="/acts">read the acts</Link>.
      </p>
    </main>
  );
}
