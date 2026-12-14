from layoutmind import DocumentEvaluator, DocumentParser

print(DocumentEvaluator.text("Order 25", "Order 25"))
parser = DocumentParser(ocr_language="eng", detect_tables=True, detect_layout=True)
# document = parser.parse("document.pdf")
# document.export_json("document.json")
# document.export_markdown("document.md")
