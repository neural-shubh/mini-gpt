import requests

url = "https://www.gutenberg.org/cache/epub/11/pg11.txt"

response = requests.get(url)
response.raise_for_status()

sample_corpus = response.text

# Remove Project Gutenberg header and footer
start = sample_corpus.find(
    "*** START OF THE PROJECT GUTENBERG EBOOK"
)
end = sample_corpus.find(
    "*** END OF THE PROJECT GUTENBERG EBOOK"
)

sample_corpus = sample_corpus[start:end]

print("Characters:", len(sample_corpus))
print(sample_corpus[:1000])