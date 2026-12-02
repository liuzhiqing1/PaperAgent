"""Original PDF page pixels with a selectable text layer in the same coordinates."""

from corpus.pdf_text import _order_page_text


def page_layout(page):
    import pymupdf

    text = _order_page_text(page)
    characters = []
    for block in page.get_text('rawdict')['blocks']:
        if block['type'] != 0:
            continue
        block_text = ''.join(''.join(c['c'] for s in line['spans'] for c in s['chars']) + '\n'
                             for line in block['lines'])
        start = text.find(block_text)
        if start < 0:
            continue
        offset = start
        for line in block['lines']:
            for span in line['spans']:
                for char in span['chars']:
                    box = pymupdf.Rect(char['bbox']) * page.rotation_matrix
                    characters.append({'offset': offset, 'text': char['c'], 'box': list(box)})
                    offset += len(char['c'])
            # Explicit newline preserves copy/selection order across PDF lines.
            characters.append({'offset': offset, 'text': '\n', 'box': None})
            offset += 1
    characters.sort(key=lambda c: c['offset'])
    return {'page': page.number + 1, 'text': text, 'width': page.rect.width,
            'height': page.rect.height, 'characters': characters}
