"""The outlines on which the two other cameras' feet are read, drawn by a net that sees the visible and the thermal image.

Either image alone loses part of some feet. A toe as warm as the cloth or the leg ahead of it has no edge in the thermal
image, and on the visible image the skin of the ankle runs on from the heel. The net therefore reads both. It is a U-Net on an
ImageNet ResNet-34 whose classes are background, the foot on the image's left and the foot on its right, so that soles that
touch stay two feet.

Its labels are the pixels on which two rough outlines agree, foot or background, the rest unlabeled, so that a part one of them
dropped or added is decided by what that part looks like in the other captures. The rough outlines lie in OUTLINES: 'visible', each
foot on the visible image, by SAM2 prompted with a box around it, and 'thermal', the foot pixels that a U-Net finds, trained on
PT-3's outlines and on outlines drawn for this study on STANDUP. Over the toes the labels are SAM2's and the segmenter's, which
drops toes. Behind the front FRONT of the foot SAM2 runs on along the ankle, so IAC-TecMed's own masks take its place, and what
lies farther than RIM_PX from the segmenter's foot is background. The nets learn from the captures whose rough outlines agree about
the foot itself, not only about its rim: Dice of at least MIN_DICE over either foot and MIN_TOE_DICE within either toe end, where a
whole row of toes is at stake yet weighs too little in the foot's Dice to move it. They are 72 of IAC-TecMed's 76 captures and 79
of CINVESTAV's 103. SAM2's outline failed a check by eye on 15 of CINVESTAV's, which therefore have no rough outline.

The visible image does not lie on the thermal one. CINVESTAV's is a crop of known size that is only shifted, and IAC-TecMed's
also differs by up to 3 % in scale, so it is laid on the thermal image by the shift, or the similarity, that best fits its
outline's edge to the thermal segmenter's (registration). In training it is also hidden from some captures and displaced on
others, so that the net takes from the visible image what is foot and from the thermal one where it ends. A foot is then read
three times, on both images and on either alone, and the probabilities are averaged, since what one image misleads the net about
the other seldom does.

Every capture is read by nets that did not learn from it. Those with rough outlines fall into FOLDS folds, IAC-TecMed's by person and
CINVESTAV's by session, and the SEEDS nets that outline a capture were not trained on its fold. The 15 others are outlined by the
nets of every fold. The sessions are those comparison/generalization/sessions.py finds where the rough outlines agree, stored beside
them, since the ones of a lesions build need these outlines first. On the outlines drawn here one session is longer by a
capture, IR100068, on which the nets that outline its other two, IR100066 and IR100067, were trained.

The edge itself is read from the thermal image, as the closed path within REACH_MM of the net's outline that follows the
temperature gradient (edge_path). Where there is no edge, the path stays on the net's outline.

Writes read_<dataset>/<name>.npz, image_left and image_right, beside the rough outlines:
    uv run python -m data.sets.outlines
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from scipy import ndimage, optimize
from skimage.draw import polygon2mask
from skimage.measure import find_contours

from data.sets.external import CINVESTAV, IAC, OUTLINES, captures, iac_own_outlines, iac_people

MIN_DICE, MIN_TOE_DICE, TOE_END = 0.90, 0.80, 0.25     # of two rough outlines, over a foot and over the front TOE_END of its length; set by looking at the outlines
PHOTO_CROP = (120, 90, 520, 390)           # CINVESTAV's thermal field in its visible image (the README's)
PHOTO_MEAN, PHOTO_SD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])     # ImageNet's
SEARCH_PX, CUT_PX = 12, 5.0                # the registration's first search, and the distance beyond which an edge point no longer pulls
FOLDS, SEEDS, EPOCHS, BATCH = 5, 3, 60, 8
UNLABELED = 255
FRONT = 0.35                               # the front share of a foot's length that holds its toes
RIM_PX = 2.0                               # how far beyond the segmenter's foot its edge may still lie
NEAR_PX, FAR_PX = 2.0, 8.0                 # the visible image's displacement in training, up to one or the other by equal chance
IMAGE = (320, 416)                         # every capture is padded to it at the bottom and the right

REACH_MM = 3.0                             # how far the edge may lie from the net's outline
POINT_PX, OFFSET_PX = 0.5, 0.25            # between the points of the path, and between the offsets tried on a point's normal
GRADIENT_SIGMA = 0.8                       # pixels
HALF_GRADIENT = 0.5                        # degC per pixel at which an edge earns half of what the sharpest earns
STAY, TURN = 0.6, 0.15                     # the cost of the full reach, and of one offset step between neighbors


def rough_outlines(capture):
    """The feet on the image's left and right by SAM2 on the visible image; the same as the capture is checked by, which are
    IAC-TecMed's own; and the thermal segmenter's foot pixels."""
    dataset, name = capture['dataset'], capture['name']
    visible = np.load(OUTLINES / f'visible_{dataset}' / f'{name}.npz')
    sam2 = visible['image_left'], visible['image_right']
    return sam2, iac_own_outlines(name) if dataset == 'IAC' else sam2, np.load(OUTLINES / f'thermal_{dataset}' / f'{name}.npy') > 0


def dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum())


def nearest_piece(visible, other_visible, segmented):
    """The thermal segmenter's component overlapping a foot's visible-image outline most, once each of its pixels has gone to
    the nearer foot, because where two soles touch it returns one blob for both."""
    nearer = ndimage.distance_transform_edt(~visible) < ndimage.distance_transform_edt(~other_visible)
    components, _ = ndimage.label(segmented & nearer)
    return components == np.bincount(components[visible], minlength=2)[1:].argmax() + 1


def front(foot, share):
    """The pixels ahead of the line that cuts off the front share of the foot's length along its long axis; toes point to row 0."""
    points = np.argwhere(foot).astype(float)
    center = points.mean(0)
    axis = np.linalg.svd(points - center, full_matrices=False)[2][0]
    along = ((np.indices(foot.shape).reshape(2, -1).T - center) @ (axis if axis[0] < 0 else -axis)).reshape(foot.shape)
    return along >= along[foot].max() - share * np.ptp(along[foot])


def rough_outlines_agree(visible, segmented):
    """Whether the segmenter and the two feet on the visible image agree about the feet themselves."""
    def dices(foot, other):
        thermal = nearest_piece(foot, other, segmented)
        toes = front(foot | thermal, TOE_END)
        return dice(foot, thermal), dice(foot & toes, thermal & toes)
    whole, toes = np.min([dices(*visible), dices(*visible[::-1])], 0)
    return whole >= MIN_DICE and toes >= MIN_TOE_DICE


def edge(mask):
    return mask & ~ndimage.binary_erosion(mask)


def similarity(pose):
    """The matrix that turns (row, column) offsets by the pose's rotation and scales them; pose is (down, right, rotation, log scale)."""
    cos, sin = np.cos(pose[2]), np.sin(pose[2])
    return np.exp(pose[3]) * np.array([[cos, sin], [-sin, cos]])


def registration(visible, segmented, shift_only):
    """The pose that lays the feet outlined on the visible image on the thermal segmenter's: the least mean distance from their
    edges to its edge, each distance cut at CUT_PX so that a leak or a toe dropped by either does not pull. shift_only: without
    rotation and scale."""
    center = np.array(segmented.shape) / 2
    points = np.concatenate([np.argwhere(edge(foot)) for foot in visible]) - center
    distance = np.minimum(ndimage.distance_transform_edt(~edge(segmented)), CUT_PX)
    distance = ndimage.gaussian_filter(distance, 1.0)      # or whole-pixel shifts, which put points on the edge's pixels, would win
    unit = np.array([1.0, 1.0, 0.01, 0.01])[:2 if shift_only else 4]      # Powell's steps in pixels, hundredths of a radian and per cent

    def cost(x):
        pose = np.zeros(4)
        pose[:len(x)] = x * unit
        return ndimage.map_coordinates(distance, (points @ similarity(pose) + center + pose[:2]).T, order=1, mode='nearest').mean()

    shifts = range(-SEARCH_PX, SEARCH_PX + 1)
    start = min((np.array([down, right, 0.0, 0.0])[:len(unit)] for down in shifts for right in shifts), key=cost)
    best = optimize.minimize(cost, start, method='Powell', options=dict(xtol=1e-2, ftol=1e-4)).x * unit
    return np.append(best, np.zeros(4 - len(best)))


def laid(image, pose):
    """An image or a mask of the visible image under the pose, the image's border repeated."""
    shape = image.shape[:2]
    center = np.array(shape)[:, None] / 2
    at = (np.linalg.inv(similarity(pose)).T @ (np.indices(shape).reshape(2, -1) - center - pose[:2, None]) + center).reshape(2, *shape)
    if image.dtype == bool:
        return ndimage.map_coordinates(image.astype(float), at, order=1) > 0.5
    return np.stack([ndimage.map_coordinates(color, at, order=1, mode='nearest') for color in np.moveaxis(image, 2, 0)], 2)


def photo(capture):
    """The visible image on the thermal image's grid."""
    if capture['dataset'] == 'IAC':
        person, time = capture['name'].split('_')
        return np.asarray(Image.open(IAC / person / f'{person}_RGB_{time}.png').convert('RGB'))
    image = Image.open(CINVESTAV / 'JPG' / f"{capture['name']}.jpg").convert('RGB').crop(PHOTO_CROP)
    return np.asarray(image.resize(capture['temp'].shape[::-1], Image.BILINEAR))


def agreed(feet, segmented, background):
    """The labels on which the two feet outlined on the visible image and the segmenter agree, with further background."""
    left, right = feet
    labels = np.full(segmented.shape, UNLABELED)
    labels[~(left | right | segmented) | background] = 0
    labels[left & segmented & ~right], labels[right & segmented & ~left] = 1, 2
    return labels


def image_planes(capture, pose):
    """A capture's input: red, green and blue of the visible image under the pose, and the temperature."""
    low, high = np.percentile(capture['temp'], [1, 99])
    thermal = np.clip((capture['temp'] - low) / (high - low), -0.2, 1.2) * 2 - 1
    colors = laid((photo(capture) / 255 - PHOTO_MEAN) / PHOTO_SD, pose)
    return np.concatenate([colors.transpose(2, 0, 1), thermal[None]]).astype(np.float32)


def example(capture):
    """A capture's input and its labels: 0 background, 1 the image-left foot, 2 the image-right one."""
    sam2, own, segmented = rough_outlines(capture)
    pose, own_pose = (registration(feet, segmented, shift_only=capture['dataset'] == 'CINVESTAV') for feet in (sam2, own))
    sam2, own = [laid(foot, pose) for foot in sam2], [laid(foot, own_pose) for foot in own]
    nearer_left = ndimage.distance_transform_edt(~own[0]) < ndimage.distance_transform_edt(~own[1])
    toes = np.where(nearer_left, front(own[0], FRONT), front(own[1], FRONT))
    beyond = ndimage.distance_transform_edt(~segmented) > RIM_PX
    return image_planes(capture, pose), np.where(toes, agreed(sam2, segmented, False), agreed(own, segmented, beyond))


class FootNet(nn.Module):
    """A U-Net on an ImageNet ResNet-34 whose first layer also reads the temperature, with one skip at the input's resolution."""

    def __init__(self):
        super().__init__()
        resnet = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
        first = nn.Conv2d(4, 64, 7, 2, 3, bias=False)
        first.weight.data = torch.cat([resnet.conv1.weight.data, resnet.conv1.weight.data.mean(1, keepdim=True)], 1)
        self.stem = nn.Sequential(first, resnet.bn1, resnet.relu)
        self.down = nn.ModuleList([nn.Sequential(resnet.maxpool, resnet.layer1), resnet.layer2, resnet.layer3, resnet.layer4])
        self.full = self.block(4, 32)
        self.up = nn.ModuleList([self.block(512 + 256, 256), self.block(256 + 128, 128), self.block(128 + 64, 96), self.block(96 + 64, 64), self.block(64 + 32, 48)])
        self.head = nn.Conv2d(48, 3, 1)

    @staticmethod
    def block(inputs, outputs):
        return nn.Sequential(nn.Conv2d(inputs, outputs, 3, 1, 1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(),
                             nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU())

    def forward(self, x):
        levels = [self.full(x), self.stem(x)]
        for down in self.down:
            levels.append(down(levels[-1]))
        h = levels.pop()
        for up in self.up:
            skip = levels.pop()
            h = up(torch.cat([F.interpolate(h, size=skip.shape[-2:], mode='bilinear', align_corners=False), skip], 1))
        return self.head(h)


def padded(image, value=0.0):
    rows, cols = image.shape[-2:]
    return F.pad(image, (0, IMAGE[1] - cols, 0, IMAGE[0] - rows), value=value)


def augmented(inputs, labels, rng):
    """A batch under flips, which trade the two feet, similarities, displacements of the visible image and changes of its color and
    of the temperature's contrast. A quarter of the captures show the temperature alone and one in twenty the visible image alone."""
    n, device = len(inputs), inputs.device
    draw = lambda low, high: torch.as_tensor(rng.uniform(low, high, n), device=device, dtype=torch.float32)
    flip = torch.as_tensor(rng.random(n) < 0.5, device=device)
    angle, scale, mirror = draw(-0.26, 0.26), torch.exp(draw(-0.25, 0.25)), torch.where(flip, -1.0, 1.0)
    rows, cols = IMAGE
    pose = torch.stack([torch.stack([mirror * scale * angle.cos(), -scale * angle.sin() * rows / cols, draw(-0.15, 0.15)], 1),
                        torch.stack([mirror * scale * angle.sin() * cols / rows, scale * angle.cos(), draw(-0.15, 0.15)], 1)], 1)
    grid = F.affine_grid(pose, inputs.shape, align_corners=False)
    reach = torch.where(torch.as_tensor(rng.random(n) < 0.5, device=device), FAR_PX, NEAR_PX)
    displacement = torch.stack([reach * draw(-1, 1) * 2 / cols, reach * draw(-1, 1) * 2 / rows], 1)[:, None, None]
    colors = F.grid_sample(inputs[:, :3], grid + displacement, padding_mode='border', align_corners=False)
    thermal = F.grid_sample(inputs[:, 3:], grid, padding_mode='border', align_corners=False)
    labels = F.grid_sample(labels[:, None].float() + 1, grid, mode='nearest', align_corners=False)[:, 0].long() - 1     # -1 outside the image
    labels = torch.where(labels < 0, UNLABELED, labels)
    labels = torch.where(flip[:, None, None] & ((labels == 1) | (labels == 2)), 3 - labels, labels)

    each = lambda value: value[:, None, None, None]
    colors = colors * each(torch.exp(draw(-0.3, 0.3))) + torch.as_tensor(rng.normal(0, 0.25, (n, 3, 1, 1)), device=device, dtype=torch.float32)
    thermal = thermal * each(torch.exp(draw(-0.3, 0.3))) + each(draw(-0.3, 0.3)) + 0.03 * torch.randn_like(thermal)
    hidden = torch.as_tensor(rng.choice(['none', 'colors', 'thermal'], n, p=[0.7, 0.25, 0.05])[:, None] == ['colors', 'thermal'], device=device)
    return torch.cat([colors * each(~hidden[:, 0]), thermal * each(~hidden[:, 1])], 1), labels


def label_loss(logits, labels):
    """Cross-entropy plus the Dice loss of the two feet, over the labeled pixels."""
    known = labels != UNLABELED
    labels = torch.where(known, labels, 0)
    prob = logits.softmax(1) * known[:, None]
    truth = F.one_hot(labels, 3).permute(0, 3, 1, 2) * known[:, None]
    overlap = 2 * (prob * truth).sum((0, 2, 3)) / (prob.sum((0, 2, 3)) + truth.sum((0, 2, 3)) + 1)
    return F.cross_entropy(logits, labels, reduction='none')[known].mean() + (1 - overlap[1:]).mean()


def train(inputs, labels, seed, device):
    torch.manual_seed(seed)
    rng, net = np.random.default_rng(seed), FootNet().to(device)
    pretrained = [*net.stem.parameters(), *net.down.parameters()]
    new = [*net.full.parameters(), *net.up.parameters(), *net.head.parameters()]
    optimizer = torch.optim.AdamW([dict(params=pretrained), dict(params=new)], weight_decay=1e-4)
    steps = EPOCHS * (len(inputs) // BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [2e-4, 1e-3], total_steps=steps, pct_start=0.1)
    for _ in range(steps):
        batch = torch.as_tensor(rng.choice(len(inputs), BATCH, replace=False))
        x, y = augmented(inputs[batch].to(device), labels[batch].to(device), rng)
        with torch.autocast('cuda', torch.bfloat16):
            loss = label_loss(net(x).float(), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return net.eval()


def foot_probability(net, x):
    """The classes' probabilities, averaged over the two images together, the thermal one alone and the visible one alone, each
    read as it is and flipped."""
    colors, thermal = x[:, :3], x[:, 3:]
    views = torch.cat([x, torch.cat([0 * colors, thermal], 1), torch.cat([colors, 0 * thermal], 1)])
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        prob, flipped = net(views).float().softmax(1), net(views.flip(-1)).float().softmax(1)
    return (prob + flipped[:, [0, 2, 1]].flip(-1)).mean(0) / 2


def largest_piece(mask):
    pieces, _ = ndimage.label(mask)
    return ndimage.binary_fill_holes(pieces == np.bincount(pieces.ravel())[1:].argmax() + 1)


def closed_outline(prob, foot):
    """The outline of one foot where its probability crosses a half, below the pixel, as points POINT_PX apart."""
    field = ndimage.gaussian_filter(np.where(ndimage.binary_dilation(foot, iterations=2), prob, 0.0), 0.7)
    outline = max(find_contours(np.pad(field, 1), 0.5), key=len) - 1        # its last point is its first
    length = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(outline, axis=0).T))])
    at = np.arange(0, length[-1], POINT_PX)
    points = np.stack([np.interp(at, length, axis) for axis in outline.T], 1)
    return ndimage.gaussian_filter1d(points, 1.5 / POINT_PX, axis=0, mode='wrap')


def edge_path(temp, points, pixel_mm):
    """The closed path through one offset per point, along the outline's normal there, that gains the most from the gradient it
    follows less the cost of leaving the outline and of turning. It is found by dynamic programming over three laps, whose
    middle one is free of where the first began."""
    along = ndimage.gaussian_filter1d(np.roll(points, -1, 0) - np.roll(points, 1, 0), 2 / POINT_PX, axis=0, mode='wrap')
    normal = np.stack([-along[:, 1], along[:, 0]], 1) / np.hypot(*along.T)[:, None]
    reach = REACH_MM / pixel_mm
    offsets = np.arange(-round(reach / OFFSET_PX), round(reach / OFFSET_PX) + 1) * OFFSET_PX
    at = points[:, None] + offsets[:, None] * normal[:, None]
    gradient = ndimage.map_coordinates(ndimage.gaussian_gradient_magnitude(temp, GRADIENT_SIGMA), at.transpose(2, 0, 1), order=1, mode='nearest')
    gain = np.tile(gradient / (gradient + HALF_GRADIENT) - STAY * (offsets / reach) ** 2, (3, 1))

    best = np.empty(gain.shape)
    best[0] = gain[0]
    came_from = np.zeros(gain.shape, int)
    for i in range(1, len(gain)):
        moves = np.stack([best[i - 1], np.append(-np.inf, best[i - 1, :-1]) - TURN, np.append(best[i - 1, 1:], -np.inf) - TURN])
        came_from[i] = np.arange(len(offsets)) - np.array([0, 1, -1])[moves.argmax(0)]
        best[i] = gain[i] + moves.max(0)
    path = [best[-1].argmax()]
    for step in came_from[:0:-1]:
        path.append(step[path[-1]])
    middle = offsets[np.array(path[::-1])[len(points):2 * len(points)]]
    return points + ndimage.gaussian_filter1d(middle, 1 / POINT_PX, mode='wrap')[:, None] * normal


def foot_outlines(temp, prob, pixel_mm):
    """The image-left and the image-right foot from the net's probabilities (classes, rows, columns), their edges on the thermal
    image; a pixel inside both stays with the net's foot, and one that the net gave to neither is left out."""
    net = [largest_piece(prob.argmax(0) == foot) for foot in (1, 2)]
    paths = [edge_path(temp, closed_outline(prob[foot], net[foot - 1]), pixel_mm) for foot in (1, 2)]
    left, right = (largest_piece(polygon2mask(temp.shape, path)) for path in paths)
    return left & (~right | net[0]), right & (~left | net[1])


def folds(shots):
    """Each capture's fold: IAC-TecMed's people in turn, CINVESTAV's sessions whole, the largest first into the smallest fold."""
    session = pd.read_csv(OUTLINES / 'sessions_CINVESTAV.csv', index_col='name').session
    session = session.reindex([shot['name'] for shot in shots if shot['dataset'] == 'CINVESTAV']).ffill().astype(int)
    fold, size = {person: k % FOLDS for k, person in enumerate(iac_people())}, np.zeros(FOLDS, int)
    for number, captured in session.value_counts().items():
        fold |= {name: size.argmin() for name in session.index[session == number]}
        size[size.argmin()] += captured
    return np.array([fold[shot['person']] for shot in shots])


if __name__ == '__main__':
    shots = list(captures(['IAC', 'CINVESTAV']))
    rough = np.array([(OUTLINES / f"visible_{shot['dataset']}" / f"{shot['name']}.npz").exists() for shot in shots])
    outlined, others = ([shot for shot, has in zip(shots, rough) if has == wanted] for wanted in (True, False))
    inputs, labels = zip(*map(example, outlined))
    inputs = torch.stack([padded(torch.as_tensor(image)) for image in [*inputs, *(image_planes(shot, np.zeros(4)) for shot in others)]])
    labels = torch.stack([padded(torch.as_tensor(label), UNLABELED) for label in labels])
    agree = np.array([rough_outlines_agree(*rough_outlines(shot)[1:]) for shot in outlined])
    fold, prob = folds(outlined), [0] * len(shots)
    for held_out in range(FOLDS):
        rest = np.flatnonzero(agree & (fold != held_out))
        nets = [train(inputs[rest], labels[rest], 100 * held_out + seed, 'cuda') for seed in range(SEEDS)]
        for i in [*np.flatnonzero(fold == held_out), *range(len(outlined), len(shots))]:
            prob[i] = prob[i] + sum(foot_probability(net, inputs[i:i + 1].cuda()) for net in nets).cpu().numpy()
        print('fold', held_out, 'trained on', len(rest), 'captures', flush=True)
    for shot, p in zip([*outlined, *others], prob):
        rows, cols = shot['temp'].shape
        left, right = foot_outlines(shot['temp'], (p / p.sum(0))[:, :rows, :cols], shot['pixel_mm'])
        out = OUTLINES / f"read_{shot['dataset']}" / f"{shot['name']}.npz"
        out.parent.mkdir(exist_ok=True)
        np.savez_compressed(out, image_left=left, image_right=right)
