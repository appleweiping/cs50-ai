import os
import random
import re
import sys

DAMPING = 0.85
SAMPLES = 10000


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python pagerank.py corpus")
    corpus = crawl(sys.argv[1])
    ranks = sample_pagerank(corpus, DAMPING, SAMPLES)
    print(f"PageRank Results from Sampling (n = {SAMPLES})")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")
    ranks = iterate_pagerank(corpus, DAMPING)
    print(f"PageRank Results from Iteration")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")


def crawl(directory):
    """
    Parse a directory of HTML pages and check for links to other pages.
    Return a dictionary where each key is a page, and values are
    a list of all other pages in the corpus that are linked to by the page.
    """
    pages = dict()

    # Extract all links from HTML files
    for filename in os.listdir(directory):
        if not filename.endswith(".html"):
            continue
        with open(os.path.join(directory, filename)) as f:
            contents = f.read()
            links = re.findall(r"<a\s+(?:[^>]*?)href=\"([^\"]*)\"", contents)
            pages[filename] = set(links) - {filename}

    # Only include links to other pages in the corpus
    for filename in pages:
        pages[filename] = set(
            link for link in pages[filename]
            if link in pages
        )

    return pages


def transition_model(corpus, page, damping_factor):
    """
    Return a probability distribution over which page to visit next,
    given a current page.

    With probability `damping_factor`, choose a link at random
    linked to by `page`. With probability `1 - damping_factor`, choose
    a link at random chosen from all pages in the corpus.
    """
    distribution = {}
    links = corpus[page]

    # A page with no outgoing links is treated as linking to every page,
    # so the surfer jumps uniformly at random.
    if not links:
        uniform = 1 / len(corpus)
        return {p: uniform for p in corpus}

    random_jump = (1 - damping_factor) / len(corpus)
    link_prob = damping_factor / len(links)
    for p in corpus:
        distribution[p] = random_jump + (link_prob if p in links else 0)
    return distribution


def sample_pagerank(corpus, damping_factor, n):
    """
    Return PageRank values for each page by sampling `n` pages
    according to transition model, starting with a page at random.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """
    counts = {page: 0 for page in corpus}

    # First sample: a page chosen uniformly at random.
    current = random.choice(list(corpus))
    counts[current] += 1

    # Each subsequent sample follows the transition model of the previous one.
    for _ in range(n - 1):
        distribution = transition_model(corpus, current, damping_factor)
        pages, weights = zip(*distribution.items())
        current = random.choices(pages, weights=weights, k=1)[0]
        counts[current] += 1

    return {page: count / n for page, count in counts.items()}


def iterate_pagerank(corpus, damping_factor):
    """
    Return PageRank values for each page by iteratively updating
    PageRank values until convergence.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """
    n = len(corpus)
    ranks = {page: 1 / n for page in corpus}

    # A dangling page (no links) contributes as if it linked to all pages.
    def links_to(target):
        for page, links in corpus.items():
            if target in links or not links:
                yield page

    while True:
        new_ranks = {}
        for page in corpus:
            total = (1 - damping_factor) / n
            for source in links_to(page):
                out = len(corpus[source]) or n
                total += damping_factor * ranks[source] / out
            new_ranks[page] = total

        # Converged when no rank moves by more than 0.001.
        if all(abs(new_ranks[p] - ranks[p]) < 0.001 for p in corpus):
            ranks = new_ranks
            break
        ranks = new_ranks

    # Normalise to guard against tiny floating-point drift.
    total = sum(ranks.values())
    return {page: rank / total for page, rank in ranks.items()}


if __name__ == "__main__":
    main()
