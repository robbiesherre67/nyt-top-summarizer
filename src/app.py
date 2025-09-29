import os
import json
from datetime import datetime
from typing import List
from pathlib import Path

import requests
import typer
from rich.console import Console
from rich.table import Table
from dotenv import load_dotenv, find_dotenv
from openai import OpenAI

console = Console()
app = typer.Typer(help="NYTimes Top Stories Summarizer (API or RSS fallback)")

NYT_HOME_RSS = "https://rss.nytimes.com/services/xml/rss/nyt/HomePage.xml"

def ensure_env_loaded():
    env_path = find_dotenv(usecwd=True)
    if not env_path:
        console.print("[yellow]No .env found in current directory[/yellow]")
    else:
        console.print(f"[cyan]Using .env: {env_path}[/cyan]")
    load_dotenv(env_path, override=True)

def fetch_top_stories(nyt_key: str, section: str = "home") -> List[dict]:
    url = f"https://api.nytimes.com/svc/topstories/v2/{section}.json"
    resp = requests.get(url, params={"api-key": nyt_key}, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data.get("results", [])

def fetch_top_stories_rss(feed_url: str = NYT_HOME_RSS) -> List[dict]:
    # no dependency: use minimal XML parsing via feedparser-like shape using requests + very rough cut
    # (We’ll just pull titles/links via NYT RSS—abstract is not guaranteed; this is a fallback.)
    try:
        import feedparser
    except ImportError:
        raise RuntimeError("feedparser not installed. Run: pip install feedparser")
    d = feedparser.parse(feed_url)
    items = []
    for e in d.entries[:25]:
        items.append({
            "title": e.get("title", ""),
            "abstract": e.get("summary", ""),
            "url": e.get("link", ""),
            "section": (e.get("tags", [{}])[0].get("term") if e.get("tags") else "Home"),
            "byline": "",
        })
    return items

def build_prompt(items: List[dict], max_items: int) -> str:
    trimmed = items[:max_items]
    blocks = []
    for i, it in enumerate(trimmed, start=1):
        title = (it.get("title") or "").strip()
        abstract = (it.get("abstract") or "").strip()
        byline = (it.get("byline") or "").strip()
        section = (it.get("section") or "").strip()
        url = (it.get("url") or "").strip()
        blocks.append(
            f"{i}. Section: {section}\nTitle: {title}\nBy: {byline}\nAbstract: {abstract}\nURL: {url}"
        )
    instructions = (
        "You are a precise news summarizer. Summarize each item below in ≤2 bullets "
        "with a neutral tone. Include who/what/where/when if notable. "
        "End with a single overall takeaway line.\n\n"
    )
    return instructions + "\n\n".join(blocks)

def save_markdown(text: str, section: str) -> str:
    project_root = Path(__file__).resolve().parents[1]
    summaries_dir = project_root / "summaries"
    summaries_dir.mkdir(parents=True, exist_ok=True)
    day = datetime.now().strftime("%Y-%m-%d")
    path = summaries_dir / f"{day}--{section}.md"
    path.write_text(text + "\n", encoding="utf-8")
    return str(path)

@app.command()
def summarize(
    section: str = typer.Option("home", help="NYT section (API mode). Ignored in RSS mode."),
    max_items: int = typer.Option(8, help="Max stories to include."),
    save: bool = typer.Option(True, help="Save to summaries/YYYY-MM-DD--section.md"),
    temperature: float = typer.Option(0.2, help="OpenAI sampling temperature."),
    use_rss: bool = typer.Option(False, help="Use NYT RSS (no API key required)."),
):
    console.print("[cyan]Loading environment...[/cyan]")
    ensure_env_loaded()

    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key:
        console.print("[red]OPENAI_API_KEY missing in .env[/red]")
        raise typer.Exit(1)

    items: List[dict] = []
    if use_rss:
        console.print("[cyan]Fetching NYT Top Stories via RSS...[/cyan]")
        try:
            items = fetch_top_stories_rss()
        except Exception as e:
            console.print(f"[red]RSS fetch error:[/red] {e}")
            raise typer.Exit(1)
    else:
        nyt_key = os.getenv("NYT_API_KEY")
        if not nyt_key:
            console.print("[red]NYT_API_KEY missing and --use-rss not set[/red]")
            raise typer.Exit(1)
        console.print(f"[cyan]Fetching NYT Top Stories via API (section={section})...[/cyan]")
        try:
            items = fetch_top_stories(nyt_key, section=section)
        except requests.HTTPError as e:
            console.print(f"[red]NYT API error:[/red] {e}")
            try:
                # show server JSON if possible
                console.print(e.response.text[:300])
            except Exception:
                pass
            raise typer.Exit(1)

    if not items:
        console.print("[yellow]No stories returned.[/yellow]")
        raise typer.Exit(0)

    console.print(f"[green]Fetched items:[/green] {len(items)}")
    console.print("[cyan]Building prompt...[/cyan]")
    prompt = build_prompt(items, max_items=max_items)
    console.print(f"Prompt length: {len(prompt)} chars")

    console.print("[cyan]Calling OpenAI...[/cyan]")
    client = OpenAI(api_key=openai_key)
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You summarize news succinctly and objectively."},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
    )
    summary = resp.choices[0].message.content.strip()
    console.print("[green]Got summary from OpenAI.[/green]")

    table = Table(title=f"NYT Top Stories – {'rss' if use_rss else section}")
    table.add_column("Summary", overflow="fold")
    table.add_row(summary)
    console.print(table)

    if save:
        console.print("[cyan]Saving markdown...[/cyan]")
        out = save_markdown(summary, "home" if use_rss else section)
        console.print(f"[green]Saved:[/green] {out}")

if __name__ == "__main__":
    app()