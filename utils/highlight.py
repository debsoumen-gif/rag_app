def highlight(text, query):
    for word in query.split():
        text = text.replace(word, f"**:red[{word}]**")
    return text
