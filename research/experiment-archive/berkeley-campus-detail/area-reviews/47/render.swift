import AppKit
import PDFKit

let files = CommandLine.arguments
let url = URL(fileURLWithPath: files[1])
guard let doc = PDFDocument(url: url) else { fatalError("Unreadable PDF") }
for pageN in files.dropFirst(2) {
    guard let index = Int(pageN), let page = doc.page(at: index - 1) else { continue }
    let size = page.bounds(for: .mediaBox).size
    let render = page.thumbnail(of: NSSize(width: 2000, height: 2000 * size.height / size.width), for: .mediaBox)
    let dst = url.deletingLastPathComponent().appendingPathComponent("page-\(index).png")
    let bits = NSBitmapImageRep(data: render.tiffRepresentation!)!
    try bits.representation(using: .png, properties: [:])!.write(to: dst)
    print("\(index): \(page.label ?? "?"): \(dst.path)")
}
