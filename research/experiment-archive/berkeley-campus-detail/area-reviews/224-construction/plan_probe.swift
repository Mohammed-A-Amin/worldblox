import AppKit
import PDFKit
let document = PDFDocument(url: URL(fileURLWithPath: CommandLine.arguments[1]))!
let destination = URL(fileURLWithPath: CommandLine.arguments[2])
for index in [31] {
    let page = document.page(at: index)!
    let thumbnail = page.thumbnail(of: NSSize(width: 1600, height: 1380), for: .mediaBox)
    let bitmap = NSBitmapImageRep(data: thumbnail.tiffRepresentation!)!
    try bitmap.representation(using: .jpeg, properties: [:])!.write(to: destination.appendingPathComponent("control-plan-\(index+1).jpg"))
}
