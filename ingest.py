import argparse
import hashlib
import time
from pathlib import Path
from App.Knowledge import embed, ensure_index
import fitz  # PyMuPDF


def chunks(text, size=2000, overlap=250):
  text = ' '.join(text.split())
  step = size - overlap
  return [
      text[i : i + size]
      for i in range(0, len(text), step)
      if len(text[i : i + size]) > 80
  ]


def embed_with_retry(texts, max_retries=5):
  for attempt in range(1, max_retries + 1):
    try:
      return embed(texts)
    except Exception as e:
      err = str(e)
      if '429' in err or 'RESOURCE_EXHAUSTED' in err:
        wait_time = 60
      else:
        # Catches RemoteProtocolError / transient network drops
        wait_time = 10 * attempt
      print(
          f'API/Network error (attempt {attempt}/{max_retries}): {e}\nRetrying'
          f' in {wait_time}s...',
          flush=True,
      )
      time.sleep(wait_time)
  raise RuntimeError('Exceeded max retries.')



def process_batch(index, batch, delay):
  # Skip vectors that already exist in Pinecone (lets you safely resume!)
  ids = [b[0] for b in batch]
  existing = index.fetch(ids=ids).vectors
  pending = [b for b in batch if b[0] not in existing]

  if not pending:
    return

  vectors = embed_with_retry([b[1] for b in pending])
  index.upsert(
      vectors=[
          {'id': b[0], 'values': v, 'metadata': b[2]}
          for b, v in zip(pending, vectors)
      ]
  )
  time.sleep(delay)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--pdf', default='Data/medical_book.pdf')
  parser.add_argument(
      '--batch-size',
      type=int,
      default=25,
      help='Chunks per batch (keep <= 25 for 100 RPM Free Tier)',
  )
  parser.add_argument(
      '--delay',
      type=float,
      default=16.0,
      help='Seconds to wait between embedding batches',
  )
  args = parser.parse_args()

  if args.delay < 0:
    parser.error('--delay must be zero or greater')

  pdf = Path(args.pdf)
  if not pdf.exists():
    raise SystemExit(f'PDF not found: {pdf}')

  index = ensure_index()

  with fitz.open(pdf) as doc:
    total_pages = len(doc)
    batch = []
    for page_number, page in enumerate(doc, start=1):
      for part, content in enumerate(chunks(page.get_text()), start=1):
        key = hashlib.sha256(
            f'{pdf.name}:{page_number}:{part}:{content}'.encode()
        ).hexdigest()
        batch.append((
            key,
            content,
            {'page': page_number, 'text': content, 'file': pdf.name},
        ))

        if len(batch) >= args.batch_size:
          process_batch(index, batch, args.delay)
          batch = []

      if page_number % 25 == 0:
        print(f'Indexed pages: {page_number}/{total_pages}', flush=True)

    if batch:
      process_batch(index, batch, args.delay)

  print('Ingestion complete!')


if __name__ == '__main__':
  main()
