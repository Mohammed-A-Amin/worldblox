import AppKit
import PDFKit
let pdf = PDFDocument(url: URL(fileURLWithPath:CommandLine.arguments[1]))!
for n in 55..<59 {
    let page = pdf.page(at:n)!
    print("PAGE", n+1, page.string ?? "")
    let image=page.thumbnail(of:NSSize(width:1450,height:1450),for:.mediaBox)
    try NSBitmapImageRep(data:image.tiffRepresentation!)!.representation(using:.png,properties:[:])!.write(to:URL(fileURLWithPath:"space-\(n+1).png"))
}
