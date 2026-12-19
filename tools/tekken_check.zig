//! Encodes every golden case with TensorFold's Tekken port and counts cases whose ids differ from mistral-common's.
const std = @import("std");
const tekken = @import("tekken");

const Case = struct { text: []const u8, ids: []const u32 };
const Golden = struct { oracle: []const u8, cases: []const Case };

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 3) {
        std.debug.print("usage: tekken_check TEKKEN_DIR GOLDEN_JSON\n", .{});
        return error.Usage;
    }
    var tok = try tekken.Tekken.load(io, init.gpa, args[1]);
    defer tok.deinit();
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, args[2], a, .limited(64 << 20));
    const golden = try std.json.parseFromSliceLeaky(Golden, a, bytes, .{ .ignore_unknown_fields = true });
    var bad: usize = 0;
    var ids_total: usize = 0;
    for (golden.cases, 0..) |c, i| {
        const got = try tok.encode(c.text, false);
        defer init.gpa.free(got);
        ids_total += c.ids.len;
        const back = try tok.decode(got, false);
        defer init.gpa.free(back);
        if (std.unicode.utf8ValidateSlice(c.text) and !std.mem.eql(u8, back, c.text)) {
            bad += 1;
            if (bad <= 5) std.debug.print("case {d} does not decode back to its text\n", .{i});
            continue;
        }
        if (std.mem.eql(u32, got, c.ids)) continue;
        bad += 1;
        if (bad <= 5) std.debug.print("case {d} differs: want {any}\n  got {any}\n", .{ i, c.ids, got });
    }
    std.debug.print("{d}/{d} cases token-exact and round-trip ({d} ids) against {s}\n", .{
        golden.cases.len - bad, golden.cases.len, ids_total, golden.oracle,
    });
    if (bad != 0) return error.Mismatch;
}
