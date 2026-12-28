// RFC 0009. Table entries count physical pages. All offsets count BF16 elements.
module {
  func.func @page_rows() -> index attributes {rsi.contract = "storage.layout@1", rsi.bank_order = "kv"} {
    %n = arith.constant 4 : index
    return %n : index
  }
  func.func @reserve(%length: index, %rows: index) -> (index, index)
      attributes {rsi.contract = "storage.reserve@1"} {
    %page_rows = func.call @page_rows() : () -> index
    %tail = arith.remui %length, %page_rows : index
    %changed = arith.addi %tail, %rows : index
    %pages = arith.ceildivui %changed, %page_rows : index
    return %tail, %pages : index, index
  }
  func.func private @offset(%table: memref<?xindex>, %position: index, %width: index) -> index {
    %page_rows = func.call @page_rows() : () -> index
    %page = arith.divui %position, %page_rows : index
    %lane = arith.remui %position, %page_rows : index
    %physical = memref.load %table[%page] : memref<?xindex>
    %base = arith.muli %physical, %page_rows : index
    %row = arith.addi %base, %lane : index
    %address = arith.muli %row, %width : index
    return %address : index
  }
  // A single row for one logical K or V slot. The caller checks the lease before a write.
  func.func @scatter(%table: memref<?xindex>, %position: index, %width: index,
                     %pool: memref<?xbf16>, %row: memref<?xbf16>) attributes {rsi.contract = "storage.scatter@1"} {
    %address = func.call @offset(%table, %position, %width) : (memref<?xindex>, index, index) -> index
    %dst = memref.subview %pool[%address] [%width] [1] : memref<?xbf16> to memref<?xbf16, strided<[1], offset: ?>>
    memref.copy %row, %dst : memref<?xbf16> to memref<?xbf16, strided<[1], offset: ?>>
    return
  }
  func.func @gather(%table: memref<?xindex>, %position: index, %width: index,
                    %pool: memref<?xbf16>, %row: memref<?xbf16>) attributes {rsi.contract = "storage.gather@1"} {
    %address = func.call @offset(%table, %position, %width) : (memref<?xindex>, index, index) -> index
    %src = memref.subview %pool[%address] [%width] [1] : memref<?xbf16> to memref<?xbf16, strided<[1], offset: ?>>
    memref.copy %src, %row : memref<?xbf16, strided<[1], offset: ?>> to memref<?xbf16>
    return
  }
}
