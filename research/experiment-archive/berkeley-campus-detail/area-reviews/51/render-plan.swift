import AppKit
import PDFKit
let doc = PDFDocument(url: URL(fileURLWithPath: CommandLine.arguments[1]))!
let page = doc.page(at: Int(CommandLine.arguments[2])! - 1)!
let image = page.thumbnail(of: NSSize(width: 1400, height: 1800), for: .mediaBox)
let bmp = NSBitmapImageRep(data: image.tiffRepresentation!)!
try bmp.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: CommandLine.arguments[3]))
